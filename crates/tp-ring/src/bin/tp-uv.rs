//! The ORACLE TWIN: the same two-QP loopback RDMA dance as
//! oracle/uverbs-oracle.c, but over the pure-Rust write-ABI + userspace data
//! path — the byte-diff harness pairs `strace ./uverbs-oracle` (ioctls) with
//! `strace ./tp-uv probe` (writes); every parameter value must agree, and
//! any layout divergence shows up as a failing syscall or a hung dance.

use std::os::fd::AsRawFd;

use tp_ring::uverbs::{UvContext, UvCq, UvWc, ACCESS_LOCAL_WRITE, ACCESS_REMOTE_WRITE};

const PORT_NUM: u8 = 1;

fn main() {
    let dev = std::env::args().nth(1).unwrap_or_else(|| "mlx5_0".into());
    let ctx = UvContext::open(&dev).expect("open context");
    println!(
        "ctx: num_comp_vectors={} tot_bfregs={} bf_reg_size={} num_uars_per_page={}",
        ctx.num_comp_vectors, ctx.uctx.tot_bfregs, ctx.uctx.bf_reg_size, ctx.uctx.num_uars_per_page
    );

    let port = ctx.query_port(PORT_NUM).expect("query_port");
    println!(
        "port: state={} max_mtu={} active_mtu={} gid_tbl_len={}",
        port.state, port.max_mtu, port.active_mtu, port.gid_tbl_len
    );

    // [dbg] static-UAR mapping prot matrix: which (cmd, prot) yields a
    // writable VMA on this kernel/platform?
    {
        use std::os::fd::AsRawFd;
        let sp = tp_ring::uverbs::page_size();
        for (cmd, name) in [(2u64, "wc"), (0u64, "reg"), (3u64, "nc")] {
            for (prot, pname) in [
                (2i32, "r"),
                (4i32, "w"),
                (6i32, "rw"),
                (3i32, "rx"),
                (7i32, "rwx"),
            ] {
                let off = ((cmd << 24) & 0xff_000000) as i64;
                let p = unsafe {
                    tp_ring::uverbs::raw_mmap(std::ptr::null_mut(), sp, prot, 1, ctx.fd.as_raw_fd(), off)
                };
                if p as isize == -1 {
                    eprintln!("[dbg] mmap {name} {pname}: FAIL");
                } else {
                    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
                    for l in maps.lines().filter(|l| l.contains("uverbs0")) {
                        eprintln!("[dbg] maps: {l}");
                    }
                    eprintln!("[dbg] mmap {name} {pname}: OK at {p:p} — writing +0x800 next", p = p);
                    let w = p as *mut u8;
                    unsafe {
                        eprintln!("[dbg] about to write");
                        (w.add(0x800) as *mut u32).write_unaligned(0x1234);
                        eprintln!("[dbg] WRITE SURVIVED");
                        tp_ring::uverbs::raw_munmap(w, sp);
                    }
                }
            }
        }
    }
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

    let mut qp1 = tp_ring::uverbs::UvQp::create(&ctx, &cq, 64, 64).expect("qp1");
    let mut qp2 = tp_ring::uverbs::UvQp::create(&ctx, &cq, 64, 64).expect("qp2");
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

    // recv on qp2 (consumed by the WRITE_WITH_IMM)
    eprintln!("[dbg] posting recv");
    qp2.post_recv(mem_ptr as u64, lkey).expect("post_recv");
    // the write: 4096 B from mem[0..] to remote mem+8192 (own MR), imm tag
    eprintln!("[dbg] posting write");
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
    eprintln!("[dbg] arming cq");
    cq.arm(false);
    eprintln!("[dbg] waiting comp event");
    let _ev_cq = UvCq::wait_event(&comp).expect("comp event");
    println!("comp-channel event delivered");

    for expected in 0..2u32 {
        let mut got = 0;
        while got < expected + 1 {
            match cq.poll().expect("poll") {
                Some(UvWc::Send(tag)) => {
                    println!("wc: send tag={tag:#x}");
                    got += 1;
                }
                Some(UvWc::RecvRdmaImm(imm)) => {
                    println!("wc: recv write-imm imm={imm:#x}");
                    got += 1;
                }
                Some(UvWc::Err(op, syn)) => panic!("wc error op={op} syndrome={syn:#x}"),
                None => std::thread::yield_now(),
            }
        }
    }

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
