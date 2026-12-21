//! ROUND 32, PHASE 2 — THE UNIFIED-MEMORY THESIS PROBE (GB10).
//!
//! Decisive experiment: register GB10 GPU-allocated memory (cuMemAlloc /
//! cuMemAllocManaged) as an RDMA MR via the pure-Rust uverbs write-ABI and
//! measure the three questions the phase's architecture hangs on:
//!
//!   (a) does RDMA WRITE to device memory work AT ALL through the mlx5
//!       NICs (GB10's device memory IS host memory — the NIC DMAs straight
//!       into the unified pool, no PCIe boundary, no GPUDirect staging)?
//!   (b) at what bandwidth vs host memory (the 11.6-11.7 GB/s ceiling
//!       measured by `tp-uv bw` on the same fabric)?
//!   (c) does a GPU kernel mid-flight observe the RDMA-written data
//!       coherently (the unified-memory coherence question: NIC DMA <-> SM
//!       L2/DRAM visibility, fenced by cuStreamSynchronize)?
//!
//! Protocol (mirrors tp-uv's pair-server/bw dance — TCP bootstrap, then
//! pure RDMA):
//!
//!   server: tp-uv-gpu server <dev> [tcp_port=18517] [buf_mb=256]
//!   client: tp-uv-gpu run <peer_ip> [tcp_port=18517] [msg=262144]
//!           [total_mb=1024]
//!
//! Legs (all reported with PASS/FAIL + the raw measurement):
//!   REG    — MR registration of the GPU allocation (the matrix entry)
//!   UMA    — CPU-direct read/write of the cuMemAlloc pointer (no
//!            cuMemcpy — the zero-staging thesis, local leg)
//!   BW     — cross-node RDMA WRITE streaming GPU-buffer -> GPU-buffer
//!            (client-measured, plain writes, poll per completion)
//!   COH-F  — client RDMA-writes a known pattern to the server's GPU
//!            buffer; the server's SM kernel sums it -> expected value
//!            (NIC-DMA write observed by an SM)
//!   COH-R  — server's SM kernel fills its buffer; server RDMA-writes it
//!            to the client's GPU buffer; the client's SM kernel sums it
//!            (SM write observed by the NIC, then by the peer's SM)
//!
//! CUDA comes in via runtime dlopen of libcuda.so.1 — tp-ring stays
//! dependency-free and builds on hosts without a GPU driver.

use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::time::Instant;

use tp_ring::uverbs::{UvContext, UvCq, UvQp, ACCESS_LOCAL_WRITE, ACCESS_REMOTE_WRITE};

const PORT_NUM: u8 = 1;
const TCP_PORT: u16 = 18517;
const BUF_MB: usize = 256;
const MSG: usize = 262_144;
const TOTAL_MB: u64 = 1024;

fn main() {
    let a1 = std::env::args().nth(1).unwrap_or_default();
    match a1.as_str() {
        "server" => {
            let dev = std::env::args().nth(2).unwrap_or_else(|| "mlx5_0".into());
            let port: u16 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(TCP_PORT);
            let buf_mb: usize = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(BUF_MB);
            server(&dev, port, buf_mb, Alloc::from_args());
        }
        "selftest" => {
            // local-only leg: kernel fill+sum over each allocation strategy —
            // isolates the SM<->host-memory question from the RDMA legs.
            selftest();
        }
        "run" => {
            let peer = std::env::args().nth(2).expect("peer ip");
            let port: u16 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(TCP_PORT);
            let msg: usize = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(MSG);
            let total_mb: u64 = std::env::args().nth(5).and_then(|s| s.parse().ok()).unwrap_or(TOTAL_MB);
            run(&peer, port, msg, total_mb, Alloc::from_args());
        }
        _ => {
            eprintln!("usage: tp-uv-gpu server [dev] [port] [buf_mb] [--managed|--host|--host-registered] | run <peer> [port] [msg] [total_mb] [--managed|--host|--host-registered]");
            std::process::exit(2);
        }
    }
}

// ---- CUDA driver API via dlopen ------------------------------------------------

#[allow(clippy::type_complexity)]
#[allow(dead_code)] // memcpy_htod kept for bring-up debugging legs
struct Cu {
    _lib: *mut std::ffi::c_void,
    init: unsafe extern "C" fn(i32) -> i32,
    device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    device_name: unsafe extern "C" fn(*mut u8, i32, i32) -> i32,
    device_attr: unsafe extern "C" fn(*mut i32, i32, i32) -> i32,
    ctx_create: unsafe extern "C" fn(*mut u64, u32, i32) -> i32,
    mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
    mem_alloc_managed: unsafe extern "C" fn(*mut u64, usize, u32) -> i32,
    memcpy_htod: unsafe extern "C" fn(u64, *const u8, usize) -> i32,
    memcpy_dtoh: unsafe extern "C" fn(*mut u8, u64, usize) -> i32,
    module_load_data: unsafe extern "C" fn(*mut u64, *const u8) -> i32,
    module_get_function: unsafe extern "C" fn(*mut u64, u64, *const u8) -> i32,
    launch_kernel: unsafe extern "C" fn(
        u64, u32, u32, u32, u32, u32, u32, u32, u64, *mut *mut u8, *mut *mut u8,
    ) -> i32,
    stream_sync: unsafe extern "C" fn(u64) -> i32,
    host_register: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
    host_unregister: unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
    host_get_device_ptr: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
    pointer_get_attr: unsafe extern "C" fn(*mut u8, i32, u64) -> i32,
}

/// Allocation strategy for the probe buffer — the round-32 matrix axis.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Alloc {
    /// cuMemAlloc — CUDA-managed device VA (needs nvidia-peermem for GUP).
    Device,
    /// cuMemAllocManaged — UVM-managed, CPU+GPU visible.
    Managed,
    /// plain host malloc — the GB10 HMM leg: SMs deref host pages directly.
    Host,
    /// host malloc + cuMemHostRegister — pinned, registered both ways.
    HostRegistered,
}

impl Alloc {
    fn from_args() -> Alloc {
        for a in std::env::args().skip(1) {
            match a.as_str() {
                "--managed" => return Alloc::Managed,
                "--host" => return Alloc::Host,
                "--host-registered" => return Alloc::HostRegistered,
                _ => {}
            }
        }
        Alloc::Device
    }
}

unsafe impl Send for Cu {}
unsafe impl Sync for Cu {}

const CU_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
const CU_ATTRIBUTE_UNIFIED_ADDRESSING: i32 = 41;

fn cu_check(rc: i32, what: &str) {
    if rc != 0 {
        panic!("CUDA driver error {what}: rc={rc}");
    }
}

/// dlsym with versioned-name fallbacks: some driver symbols publish only
/// _v2/_v4 variants in newer toolkits; try the plain name first, then the
/// versioned aliases.
fn cu_open() -> Cu {
    unsafe {
        extern "C" {
            fn dlopen(path: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
            fn dlsym(handle: *mut std::ffi::c_void, name: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        }
        let lib = dlopen(b"libcuda.so.1\0".as_ptr().cast(), 2 /* RTLD_NOW */);
        if lib.is_null() {
            panic!("dlopen libcuda.so.1 failed — no NVIDIA driver on this host");
        }
        fn sym(
            lib: *mut std::ffi::c_void,
            dlsym: unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_char) -> *mut std::ffi::c_void,
            names: &[&str],
        ) -> *mut std::ffi::c_void {
            for n in names {
                let c = std::ffi::CString::new(*n).unwrap().into_raw();
                let p = unsafe { dlsym(lib, c) };
                drop(unsafe { std::ffi::CString::from_raw(c) });
                if !p.is_null() {
                    return p;
                }
            }
            panic!("dlsym {:?} failed (tried all aliases)", names);
        }
        let d = dlsym;
        macro_rules! tfn {
            ($ty:ty, [$($n:expr),+]) => {
                std::mem::transmute::<*mut std::ffi::c_void, $ty>(sym(lib, d, &[$($n),+]))
            };
        }
        let cu = Cu {
            _lib: lib,
            init: tfn!(unsafe extern "C" fn(i32) -> i32, ["cuInit"]),
            device_get: tfn!(unsafe extern "C" fn(*mut i32, i32) -> i32, ["cuDeviceGet"]),
            device_name: tfn!(unsafe extern "C" fn(*mut u8, i32, i32) -> i32, ["cuDeviceGetName"]),
            device_attr: tfn!(unsafe extern "C" fn(*mut i32, i32, i32) -> i32, ["cuDeviceGetAttribute"]),
            ctx_create: tfn!(
                unsafe extern "C" fn(*mut u64, u32, i32) -> i32,
                ["cuCtxCreate", "cuCtxCreate_v4", "cuCtxCreate_v2"]
            ),
            mem_alloc: tfn!(
                unsafe extern "C" fn(*mut u64, usize) -> i32,
                ["cuMemAlloc", "cuMemAlloc_v2"]
            ),
            mem_alloc_managed: tfn!(
                unsafe extern "C" fn(*mut u64, usize, u32) -> i32,
                ["cuMemAllocManaged"]
            ),
            memcpy_htod: tfn!(
                unsafe extern "C" fn(u64, *const u8, usize) -> i32,
                ["cuMemcpyHtoD", "cuMemcpyHtoD_v2"]
            ),
            memcpy_dtoh: tfn!(
                unsafe extern "C" fn(*mut u8, u64, usize) -> i32,
                ["cuMemcpyDtoH", "cuMemcpyDtoH_v2"]
            ),
            module_load_data: tfn!(
                unsafe extern "C" fn(*mut u64, *const u8) -> i32,
                ["cuModuleLoadData"]
            ),
            module_get_function: tfn!(
                unsafe extern "C" fn(*mut u64, u64, *const u8) -> i32,
                ["cuModuleGetFunction"]
            ),
            launch_kernel: tfn!(
                unsafe extern "C" fn(u64, u32, u32, u32, u32, u32, u32, u32, u64, *mut *mut u8, *mut *mut u8) -> i32,
                ["cuLaunchKernel"]
            ),
            stream_sync: tfn!(unsafe extern "C" fn(u64) -> i32, ["cuStreamSynchronize"]),
            host_register: tfn!(
                unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
                ["cuMemHostRegister", "cuMemHostRegister_v2"]
            ),
            host_unregister: tfn!(
                unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
                ["cuMemHostUnregister", "cuMemHostUnregister_v2"]
            ),
            host_get_device_ptr: tfn!(
                unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
                ["cuMemHostGetDevicePointer", "cuMemHostGetDevicePointer_v2"]
            ),
            pointer_get_attr: tfn!(
                unsafe extern "C" fn(*mut u8, i32, u64) -> i32,
                ["cuPointerGetAttribute", "cuPointerGetAttribute_v2"]
            ),
        };
        cu_check((cu.init)(0), "cuInit");
        cu
    }
}

/// sum64: one thread sums n u64 cells of `buf` into `out`.
/// fill64: one thread writes k+8i at byte offset 8i of `buf`.
const PTX: &str = r#"
.version 8.0
.target sm_90
.address_size 64
.visible .entry sum64(
  .param .u64 buf,
  .param .u64 out,
  .param .u32 n
)
{
  .reg .b64 %rb, %ro, %ri, %rs, %rn64, %tmp;
  .reg .u32 %rn;
.pragma "nounroll";
  .reg .pred %p;
  ld.param.u64 %rb, [buf];
  ld.param.u64 %ro, [out];
  ld.param.u32 %rn, [n];
  cvt.u64.u32 %rn64, %rn;
  mov.u64 %rs, 0;
  mov.u64 %ri, 0;
LOOP:
  setp.ge.u64 %p, %ri, %rn64;
  @%p bra DONE;
  ld.global.u64 %tmp, [%rb];
  add.u64 %rb, %rb, 8;
  add.u64 %rs, %rs, %tmp;
  add.u64 %ri, %ri, 8;
  bra LOOP;
DONE:
  st.global.u64 [%ro], %rs;
  ret;
}
.visible .entry fill64(
  .param .u64 buf,
  .param .u32 n,
  .param .u64 k
)
{
  .reg .b64 %rb, %ri, %rn64, %rk, %v;
  .reg .u32 %rn;
.pragma "nounroll";
  .reg .pred %p;
  ld.param.u64 %rb, [buf];
  ld.param.u32 %rn, [n];
  ld.param.u64 %rk, [k];
  cvt.u64.u32 %rn64, %rn;
  mov.u64 %ri, 0;
LOOP:
  setp.ge.u64 %p, %ri, %rn64;
  @%p bra DONE;
  add.u64 %v, %rk, %ri;
  st.global.u64 [%rb], %v;
  add.u64 %rb, %rb, 8;
  add.u64 %ri, %ri, 8;
  bra LOOP;
DONE:
  ret;
}
"#;

struct Gpu {
    cu: Cu,
    buf: u64,
    buf_len: usize,
    out: u64,
    f_sum: u64,
    f_fill: u64,
    _host: Option<Box<[u8]>>,
}

impl Gpu {
    fn new(buf_len: usize, alloc: Alloc) -> Gpu {
        let cu = cu_open();
        let mut dev = 0i32;
        cu_check(unsafe { (cu.device_get)(&mut dev, 0) }, "cuDeviceGet");
        let mut name = [0u8; 96];
        unsafe { (cu.device_name)(name.as_mut_ptr(), name.len() as i32 - 1, dev) };
        let name_end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        let mut maj = 0i32;
        let mut min = 0i32;
        let mut ua = 0i32;
        unsafe {
            (cu.device_attr)(&mut maj, CU_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
            (cu.device_attr)(&mut min, CU_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
            (cu.device_attr)(&mut ua, CU_ATTRIBUTE_UNIFIED_ADDRESSING, dev);
        }
        println!(
            "GPU: {} sm_{}{} unified_addressing={ua}",
            String::from_utf8_lossy(&name[..name_end]),
            maj,
            min
        );
        let mut ctx = 0u64;
        cu_check(unsafe { (cu.ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate");

        let mut host_store: Option<Box<[u8]>> = None;
        let buf: u64 = match alloc {
            Alloc::Device => {
                let mut b = 0u64;
                cu_check(unsafe { (cu.mem_alloc)(&mut b, buf_len) }, "cuMemAlloc");
                b
            }
            Alloc::Managed => {
                let mut b = 0u64;
                cu_check(unsafe { (cu.mem_alloc_managed)(&mut b, buf_len, 1) }, "cuMemAllocManaged");
                b
            }
            Alloc::Host | Alloc::HostRegistered => {
                // page-aligned host allocation (madvise hugepage-friendly)
                let mut v = vec![0u8; buf_len + 4096].into_boxed_slice();
                let base = v.as_ptr() as usize;
                let aligned = (base + 4095) & !4095;
                let p = aligned as *mut std::ffi::c_void;
                if alloc == Alloc::HostRegistered {
                    // flags: CU_MEMHOSTREGISTER_DEVICEMAP(0x2)|PORTABLE(0x1)? —
                    // 0x2 alone suffices for GPU access.
                    cu_check(unsafe { (cu.host_register)(p, buf_len, 0x2) }, "cuMemHostRegister");
                }
                let mut dp = 0u64;
                if alloc == Alloc::HostRegistered {
                    cu_check(unsafe { (cu.host_get_device_ptr)(&mut dp, p, 0) }, "cuMemHostGetDevicePointer");
                }
                // leak the box into our holder; kernel uses the VA directly
                let ret = if alloc == Alloc::HostRegistered { dp } else { p as u64 };
                host_store = Some(v);
                ret
            }
        };
        // CU_POINTER_ATTRIBUTE_MEMORY_TYPE: 1=host 2=device 3=managed
        let mut mtype = 0i32;
        let rc = unsafe { (cu.pointer_get_attr)(&mut mtype as *mut i32 as *mut u8, 0, buf) };
        let mtype_str = if rc == 0 {
            match mtype {
                1 => "host".to_string(),
                2 => "device".to_string(),
                3 => "managed".to_string(),
                _ => format!("unknown({mtype})"),
            }
        } else {
            format!("attr-rc={rc}")
        };
        println!(
            "ALLOC {:?}: va={buf:#x} len={buf_len} cuda_memory_type={mtype_str}",
            alloc
        );
        // trim the host_store header: keep the box whole (the buffer VA is
        // inside it); nothing else to do.
        let mut out = 0u64;
        cu_check(unsafe { (cu.mem_alloc)(&mut out, 8) }, "cuMemAlloc(out)");
        let mut module = 0u64;
        // cuModuleLoadData parses the image until NUL — a plain &str is NOT
        // nul-terminated (the rc=218 found on the GB10).
        let image = format!("{PTX}\0");
        cu_check(unsafe { (cu.module_load_data)(&mut module, image.as_ptr()) }, "cuModuleLoadData");
        let mut f_sum = 0u64;
        let mut f_fill = 0u64;
        cu_check(unsafe { (cu.module_get_function)(&mut f_sum, module, b"sum64\0".as_ptr()) }, "GetFunction(sum64)");
        cu_check(unsafe { (cu.module_get_function)(&mut f_fill, module, b"fill64\0".as_ptr()) }, "GetFunction(fill64)");
        Gpu { cu, buf, buf_len, out, f_sum, f_fill, _host: host_store }
    }

    /// The composite leg: reg_mr already pinned these pages (mlx5), now ask
    /// CUDA to make the SAME range device-accessible. If cuMemHostRegister
    /// succeeds on RDMA-registered memory, one buffer serves both the SMs
    /// and the NIC — the unified-memory thesis in its strongest form.
    fn host_register_late(&self) -> Result<(), i32> {
        // flags from env (default 0x2 DEVICEMAP); the flags-vs-bandwidth
        // question is part of the round's matrix.
        let flags: u32 = std::env::var("TEMPURA_HR_FLAGS")
            .ok()
            .and_then(|s| {
                if let Some(hex) = s.strip_prefix("0x") {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    s.parse::<u32>().ok()
                }
            })
            .unwrap_or(0x2);
        let rc = unsafe { (self.cu.host_register)(self.buf as *mut std::ffi::c_void, self.buf_len, flags) };
        if rc != 0 {
            return Err(rc);
        }
        let mut dp = 0u64;
        let rc3 = unsafe { (self.cu.host_get_device_ptr)(&mut dp, self.buf as *mut std::ffi::c_void, 0) };
        if rc3 == 0 && dp != 0 && dp != self.buf {
            println!("HOST-REGISTER: device ptr {dp:#x} != host va {:#x} — using the device ptr", self.buf);
            // NOTE: can't reassign self.buf (shared with the RDMA side); the
            // run() flow must use gpu_buf_for_kernel() below.
        }
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }

    /// After host_register_late, kernels must use the device pointer when it
    /// differs from the host VA.
    fn buf_for_kernel(&self) -> u64 {
        let mut dp = 0u64;
        let rc = unsafe { (self.cu.host_get_device_ptr)(&mut dp, self.buf as *mut std::ffi::c_void, 0) };
        if rc == 0 && dp != 0 {
            dp
        } else {
            self.buf
        }
    }

    fn sum(&self, kbuf: u64) -> u64 {
        // n is the BYTE count: the PTX loop counts %ri in bytes
        let n = self.buf_len as u32;
        let mut params: [*mut u8; 3] = [
            &kbuf as *const u64 as *mut u8,
            &self.out as *const u64 as *mut u8,
            &n as *const u32 as *mut u8,
        ];
        cu_check(
            unsafe {
                (self.cu.launch_kernel)(self.f_sum, 1, 1, 1, 1, 1, 1, 0, 0, params.as_mut_ptr(), std::ptr::null_mut())
            },
            "launch(sum64)",
        );
        cu_check(unsafe { (self.cu.stream_sync)(0) }, "sync(sum64)");
        let mut v = 0u64;
        cu_check(unsafe { (self.cu.memcpy_dtoh)(&mut v as *mut u64 as *mut u8, self.out, 8) }, "DtoH(sum)");
        v
    }

    fn fill(&self, kbuf: u64, k: u64) {
        let n = self.buf_len as u32;
        let mut params: [*mut u8; 3] = [
            &kbuf as *const u64 as *mut u8,
            &n as *const u32 as *mut u8,
            &k as *const u64 as *mut u8,
        ];
        cu_check(
            unsafe {
                (self.cu.launch_kernel)(self.f_fill, 1, 1, 1, 1, 1, 1, 0, 0, params.as_mut_ptr(), std::ptr::null_mut())
            },
            "launch(fill64)",
        );
        cu_check(unsafe { (self.cu.stream_sync)(0) }, "sync(fill64)");
    }
}

fn tcp_send_line(s: &mut TcpStream, line: &str) {
    s.write_all(line.as_bytes()).unwrap();
    s.write_all(b"\n").unwrap();
}

fn tcp_recv_line(s: &mut TcpStream) -> String {
    let mut line = Vec::new();
    let mut b = [0u8; 1];
    loop {
        s.read_exact(&mut b).unwrap();
        if b[0] == b'\n' {
            break;
        }
        line.push(b[0]);
    }
    String::from_utf8(line).unwrap()
}

fn tcp_recv_u64(s: &mut TcpStream) -> u64 {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).unwrap();
    u64::from_be_bytes(b)
}

fn tcp_send_u64(s: &mut TcpStream, v: u64) {
    s.write_all(&v.to_be_bytes()).unwrap();
}

/// fill64 writes k+8i at cell i; sum64 sums cells. Both mod 2^64.
fn expected_sum_wrapping(n: u64, k: u64) -> u64 {
    n.wrapping_mul(k).wrapping_add(8u64.wrapping_mul(n.saturating_sub(1).saturating_mul(n) / 2))
}

// ---- shared RDMA-side setup -----------------------------------------------------

struct Side {
    ctx: UvContext,
    _comp: std::fs::File,
    cq: UvCq,
    qp: UvQp,
    lkey: u32,
    rkey: u32,
    va: u64,
    gid_idx: u8,
}

fn setup_side(dev: &str, gpu_buf: u64, buf_len: usize) -> Side {
    let ctx = UvContext::open(dev).expect("open ctx");
    let port = ctx.query_port(PORT_NUM).expect("query_port");
    let (lkey, rkey) = match ctx.reg_mr(gpu_buf as *mut u8, buf_len, ACCESS_LOCAL_WRITE | ACCESS_REMOTE_WRITE) {
        Ok((_mr, l, r)) => {
            println!("REG cuda-mr OK: lkey={l} rkey={r} va={gpu_buf:#x} len={buf_len}");
            (l, r)
        }
        Err(e) => panic!("REG cuda-mr FAILED (the matrix entry): {e:?}"),
    };
    let comp = ctx.create_comp_channel().expect("comp channel");
    let cq = ctx.create_cq(256, Some(comp.as_raw_fd()), 0).expect("cq");
    let mut qp = UvQp::create(&ctx, &cq, 64, 0).expect("qp");
    qp.to_init(&ctx, PORT_NUM).expect("INIT");
    let (gid_idx, _gid) = ctx.pick_gid(PORT_NUM, port.gid_tbl_len).expect("gid");
    Side { ctx, _comp: comp, cq, qp, lkey, rkey, va: gpu_buf, gid_idx: gid_idx as u8 }
}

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

fn route_dev(peer_ip: &Ipv4Addr) -> String {
    let _ = peer_ip;
    std::env::var("TP_GPU_DEV").unwrap_or_else(|_| "mlx5_0".into())
}

fn ship_all(side: &mut Side, peer_va: u64, peer_rkey: u32, buf_len: usize) {
    let total = buf_len as u64;
    let mut off = 0u64;
    while off < total {
        let chunk = (MSG as u64).min(total - off) as u32;
        side.qp
            .post_write(
                &mut side.cq,
                None,
                (side.va + off) as u64,
                side.lkey,
                chunk,
                peer_va + off,
                peer_rkey,
                0,
            )
            .expect("post_write");
        while side.cq.poll().expect("poll").is_none() {
            std::thread::yield_now();
        }
        off += chunk as u64;
    }
}

fn selftest() {
    let buf_len = 64 * 1024 * 1024;
    for strat in [Alloc::Device, Alloc::Managed, Alloc::Host, Alloc::HostRegistered] {
        let tag = format!("SELFTEST {strat:?}");
        let gpu = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Gpu::new(buf_len, strat))) {
            Ok(g) => g,
            Err(_) => {
                println!("{tag}: ALLOC FAILED");
                continue;
            }
        };
        println!("{tag}: va={:#x}", gpu.buf);
        let n = (buf_len / 8) as u64;
        // decompose: (1) HtoD pattern -> kernel sum isolates sum64;
        // (2) kernel fill -> DtoH readback isolates fill64.
        let cells = buf_len / 8;
        let mut host = vec![0u64; cells];
        for (i, v) in host.iter_mut().enumerate() {
            *v = i as u64;
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cu_check(unsafe { (gpu.cu.memcpy_htod)(gpu.buf, host.as_ptr() as *const u8, buf_len) }, "HtoD");
            let s1 = gpu.sum(gpu.buf);
            let expect1 = (0..cells as u64).fold(0u64, |a, i| a.wrapping_add(i));
            let k = 0x1234_5678_9abc_def0u64;
            gpu.fill(gpu.buf, k);
            let mut back = vec![0u64; cells];
            cu_check(unsafe { (gpu.cu.memcpy_dtoh)(back.as_mut_ptr() as *mut u8, gpu.buf, buf_len) }, "DtoH");
            let expect2 = expected_sum_wrapping(n, k);
            let s2 = back.iter().fold(0u64, |a, v| a.wrapping_add(*v));
            let cells_ok = back.iter().enumerate().filter(|(i, v)| **v == k.wrapping_add(8 * *i as u64)).count();
            (s1 == expect1, s2 == expect2, s1, expect1, s2, expect2, cells_ok)
        }));
        match r {
            Ok((sum_ok, fill_ok, s1, e1, s2, e2, cells_ok)) => println!(
                "{tag}: sum64({}) got {s1} expect {e1}; fill64({}) got {s2} expect {e2}; fill cells exact {cells_ok}/{}",
                if sum_ok { "PASS" } else { "FAIL" },
                if fill_ok { "PASS" } else { "FAIL" },
                cells
            ),
            Err(_) => println!("{tag}: KERNEL ACCESS FAILED (panic)"),
        }
    }
    println!("SELFTEST DONE");
}

// ---- server ---------------------------------------------------------------------

fn server(dev: &str, tcp_port: u16, buf_mb: usize, alloc: Alloc) {
    let buf_len = buf_mb * 1024 * 1024;
    let gpu = Gpu::new(buf_len, alloc);
    let mut side = setup_side(dev, gpu.buf, buf_len);
    let port = side.ctx.query_port(PORT_NUM).unwrap();
    let (_, gid) = side.ctx.pick_gid(PORT_NUM, port.gid_tbl_len).unwrap();

    let listener = TcpListener::bind(("0.0.0.0", tcp_port)).expect("bind");
    eprintln!("gpurdma-server {dev}: listening on {tcp_port}, buf {buf_mb} MiB, alloc={alloc:?}");
    let (mut tcp, _a) = listener.accept().expect("accept");
    send_record(&mut tcp, side.qp.qpn, side.rkey, side.va, gid);
    let (peer_qpn, peer_rkey, peer_va, peer_gid) = recv_record(&mut tcp);
    side.qp
        .to_rtr(&mut side.ctx, peer_qpn, peer_gid, side.gid_idx, port.active_mtu, PORT_NUM)
        .expect("RTR");
    side.qp.to_rts(&mut side.ctx).expect("RTS");
    eprintln!("server: RTR/RTS done");
    if alloc == Alloc::Host {
        match gpu.host_register_late() {
            Ok(_) => println!("COMPOSITE(server): cuMemHostRegister on RDMA-registered memory OK"),
            Err(rc) => println!("COMPOSITE(server): cuMemHostRegister FAILED rc={rc}"),
        }
    }

    loop {
        let line = tcp_recv_line(&mut tcp);
        match line.as_str() {
            "SUM" => {
                let s = gpu.sum(gpu.buf_for_kernel());
                tcp_send_u64(&mut tcp, s);
            }
            cmd if cmd.starts_with("FILL") => {
                let k: u64 = cmd.split_whitespace().nth(1).unwrap().parse().unwrap();
                gpu.fill(gpu.buf_for_kernel(), k);
                // fence: cuStreamSynchronize ran inside fill(); the SM-written
                // data must now be visible to the NIC -> write it to the peer.
                ship_all(&mut side, peer_va, peer_rkey, buf_len);
                tcp_send_line(&mut tcp, "FILLED");
            }
            "QUIT" => break,
            other => {
                eprintln!("server: unknown command {other:?}");
                break;
            }
        }
    }
    eprintln!("server: done");
}

// ---- client ---------------------------------------------------------------------

fn run(peer: &str, tcp_port: u16, msg: usize, total_mb: u64, alloc: Alloc) {
    let ip: Ipv4Addr = peer.parse().expect("peer must be an IPv4 addr");
    let dev = route_dev(&ip);
    let buf_len = BUF_MB * 1024 * 1024;
    let gpu = Gpu::new(buf_len, alloc);
    let mut side = setup_side(&dev, gpu.buf, buf_len);
    let port = side.ctx.query_port(PORT_NUM).unwrap();
    let (_, gid) = side.ctx.pick_gid(PORT_NUM, port.gid_tbl_len).unwrap();

    let mut tcp = TcpStream::connect((ip, tcp_port)).expect("connect");
    let (peer_qpn, peer_rkey, peer_va, peer_gid) = recv_record(&mut tcp);
    send_record(&mut tcp, side.qp.qpn, side.rkey, side.va, gid);
    side.qp
        .to_rtr(&mut side.ctx, peer_qpn, peer_gid, side.gid_idx, port.active_mtu, PORT_NUM)
        .expect("RTR");
    side.qp.to_rts(&mut side.ctx).expect("RTS");
    eprintln!("client: RTR/RTS done vs qpn {peer_qpn}");

    // LEG UMA: CPU-direct read/write of the cuMemAlloc pointer.
    {
        let p = gpu.buf as *mut u64;
        let n = buf_len / 8;
        let t0 = Instant::now();
        unsafe {
            for i in 0..n {
                p.add(i).write(i as u64);
            }
        }
        let w = t0.elapsed();
        let mut s = 0u64;
        let t1 = Instant::now();
        unsafe {
            for i in 0..n {
                s = s.wrapping_add(p.add(i).read());
            }
        }
        let r = t1.elapsed();
        let expect = (0..n as u64).fold(0u64, |a, i| a.wrapping_add(i));
        println!(
            "UMA CPU-direct: {} MiB write {:?} ({:.1} GB/s), read+sum {:?} ({:.1} GB/s), sum={} expect={} -> {}",
            buf_len / 1024 / 1024,
            w,
            buf_len as f64 / w.as_secs_f64() / 1e9,
            r,
            buf_len as f64 / r.as_secs_f64() / 1e9,
            s,
            expect,
            if s == expect { "PASS" } else { "FAIL" }
        );
    }

    // LEG BW: RDMA WRITE streaming GPU -> GPU.
    {
        let total = total_mb * 1024 * 1024;
        let msg = msg.max(64);
        let iters = (total / msg as u64).max(8);
        for i in 0..5u64 {
            // plain WRITE (no imm): the probe QPs are RQ-less
            side.qp
                .post_write(&mut side.cq, None, side.va, side.lkey, msg as u32, peer_va, peer_rkey, i)
                .expect("warm post");
            while side.cq.poll().expect("poll").is_none() {}
        }
        let t0 = Instant::now();
        for i in 0..iters {
            side.qp
                .post_write(&mut side.cq, None, side.va, side.lkey, msg as u32, peer_va, peer_rkey, i)
                .expect("post");
            while side.cq.poll().expect("poll").is_none() {}
        }
        let el = t0.elapsed();
        let bytes = iters * msg as u64;
        println!(
            "BW GPU->GPU RDMA WRITE: msg={msg} iters={iters} total={:.2} GiB in {:?} = {:.2} GB/s",
            bytes as f64 / (1u64 << 30) as f64,
            el,
            bytes as f64 / el.as_secs_f64() / 1e9
        );
    }

    // LEG COH-F: the server's SM kernel must observe the RDMA-written bytes.
    {
        // THE COMPOSITE: the buffer is already RDMA-registered (setup_side);
        // now make it device-accessible too. This is the load-bearing leg.
        if alloc == Alloc::Host {
            match gpu.host_register_late() {
                Ok(_) => println!("COMPOSITE: cuMemHostRegister on RDMA-registered memory OK — one buffer, NIC + SM"),
                Err(rc) => println!("COMPOSITE: cuMemHostRegister on RDMA-registered memory FAILED rc={rc}"),
            }
        }
        gpu.fill(gpu.buf_for_kernel(), 1);
        let n = (buf_len / 8) as u64;
        let expect = expected_sum_wrapping(n, 1);
        ship_all(&mut side, peer_va, peer_rkey, buf_len);
        tcp_send_line(&mut tcp, "SUM");
        let s = tcp_recv_u64(&mut tcp);
        println!(
            "COH-F NIC-DMA write -> SM kernel sum: got {s} expect {expect} -> {}",
            if s == expect { "PASS" } else { "FAIL" }
        );
    }

    // LEG COH-R: server SM fill -> NIC read -> client SM sum.
    {
        let k: u64 = 0x5A00_0000_0000_0001;
        tcp_send_line(&mut tcp, &format!("FILL {k}"));
        let ack = tcp_recv_line(&mut tcp);
        assert_eq!(ack, "FILLED");
        let n = (buf_len / 8) as u64;
        let expect = expected_sum_wrapping(n, k);
        let s = gpu.sum(gpu.buf_for_kernel());
        println!(
            "COH-R SM fill -> NIC read -> peer SM sum: got {s} expect {expect} -> {}",
            if s == expect { "PASS" } else { "FAIL" }
        );
    }

    tcp_send_line(&mut tcp, "QUIT");
    println!("GPURDMA ALL LEGS DONE");
}
