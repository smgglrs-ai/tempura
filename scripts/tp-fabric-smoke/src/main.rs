use nixl_sys::{
    Agent, MemType, MemoryRegion, NixlDescriptor, NotificationMap, OptArgs, XferDescList, XferOp,
    XferStatus,
};
use std::time::{Duration, Instant};

const BUF_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
struct DramBuf {
    data: Vec<u8>,
    _handle: Option<nixl_sys::RegistrationHandle>,
}

impl MemoryRegion for DramBuf {
    unsafe fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }
    fn size(&self) -> usize {
        self.data.len()
    }
}

impl NixlDescriptor for DramBuf {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }
    fn device_id(&self) -> u64 {
        0
    }
}

fn ucx_agent(name: &str) -> Agent {
    let agent = Agent::new(name).expect("agent create");
    let (_mems, params) = agent.get_plugin_params("UCX").expect("ucx params");
    let _backend = agent.create_backend("UCX", &params).expect("ucx backend");
    agent
}

fn pattern(i: usize) -> u8 {
    ((i * 31 + 7) % 251) as u8
}

fn checksum(buf: &[u8]) -> u64 {
    buf.iter().enumerate().fold(0u64, |a, (i, &b)| {
        a.wrapping_mul(31)
            .wrapping_add(b as u64)
            .wrapping_add(i as u64)
    })
}

fn main() {
    let mode = std::env::args()
        .nth(1)
        .expect("usage: fab <recv|send> [remote-md-file] [remote-addr]");
    if mode == "recv" {
        let agent = ucx_agent("tp-fab-recv");
        let mut buf = DramBuf {
            data: vec![0u8; BUF_BYTES],
            _handle: None,
        };
        let handle = agent.register_memory(&buf, None).expect("register");
        buf._handle = Some(handle);
        let md = agent.get_local_md().expect("local md");
        use std::io::Write;
        let mut out = std::fs::File::create("/tmp/opencode/recv-md.bin").expect("md file");
        out.write_all(&md).unwrap();
        drop(out);
        eprintln!("RECV_ADDR {:x}", buf.data.as_ptr() as usize);
        eprintln!(
            "recv: announced {} bytes md, waiting for notification",
            md.len()
        );
        let deadline = Instant::now() + Duration::from_secs(180);
        let mut notifs = NotificationMap::new().expect("notif map");
        loop {
            agent
                .get_notifications(&mut notifs, None)
                .expect("get notifs");
            let mut found = false;
            for agent_name in notifs.agents() {
                let agent_name = agent_name.expect("agent name");
                let n = notifs.get_notifications_size(&agent_name).expect("size");
                for i in 0..n {
                    let msg = notifs
                        .get_notification_bytes(&agent_name, i)
                        .expect("notif");
                    eprintln!(
                        "recv: notif from {}: {:?}",
                        agent_name,
                        String::from_utf8_lossy(&msg)
                    );
                    if msg == b"FAB_DONE" {
                        found = true;
                    }
                }
            }
            if found {
                break;
            }
            if Instant::now() > deadline {
                panic!("recv: notification timeout");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let cs = checksum(&buf.data);
        let ok = buf.data.iter().enumerate().all(|(i, &b)| b == pattern(i));
        if ok {
            println!("RECV_VERIFY_OK checksum={}", cs);
        } else {
            panic!("recv: VERIFY FAIL cs={}", cs);
        }
    } else if mode == "send" {
        let md_file = std::env::args().nth(2).expect("send needs remote md file");
        let remote_addr = usize::from_str_radix(
            std::env::args()
                .nth(3)
                .expect("send needs remote addr")
                .trim_start_matches("0x"),
            16,
        )
        .expect("addr parse");
        let agent = ucx_agent("tp-fab-send");
        let mut buf = DramBuf {
            data: vec![0u8; BUF_BYTES],
            _handle: None,
        };
        for (i, b) in buf.data.iter_mut().enumerate() {
            *b = pattern(i);
        }
        let handle = agent.register_memory(&buf, None).expect("register");
        buf._handle = Some(handle);
        let remote_md = std::fs::read(&md_file).expect("read remote md");
        let remote_name = agent.load_remote_md(&remote_md).expect("load remote md");
        eprintln!("send: remote agent = {}", remote_name);
        let mut local = XferDescList::new(MemType::Dram).expect("local dlist");
        local.add_desc(buf.data.as_ptr() as usize, BUF_BYTES, 0);
        let mut remote = XferDescList::new(MemType::Dram).expect("remote dlist");
        remote.add_desc(remote_addr, BUF_BYTES, 0);
        let mut args = OptArgs::new().expect("opt args");
        args.set_has_notification(true).expect("set notif flag");
        args.set_notification_message(b"FAB_DONE")
            .expect("set notif msg");
        let t0 = Instant::now();
        let req = agent
            .create_xfer_req(XferOp::Write, &local, &remote, &remote_name, Some(&args))
            .expect("create xfer");
        agent.post_xfer_req(&req, None).expect("post xfer");
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let st = agent.get_xfer_status(&req).expect("xfer status");
            if st == XferStatus::Success {
                break;
            }
            if Instant::now() > deadline {
                panic!("send: transfer timeout (status {:?})", st);
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        let dt = t0.elapsed();
        println!(
            "SEND_OK {} bytes in {:?} = {:.2} GB/s over the fabric",
            BUF_BYTES,
            dt,
            BUF_BYTES as f64 / dt.as_secs_f64() / 1e9
        );
    } else {
        panic!("unknown mode");
    }
}
