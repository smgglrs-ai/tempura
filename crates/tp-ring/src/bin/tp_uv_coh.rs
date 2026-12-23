//! `tp-uv-coh` — ROUND 33: the round-32 COH-F/COH-R coherence probes
//! promoted to WIRE-LEVEL tests. A real multi-process ring (UvWire, the
//! uverbs write-ABI transport) with `TEMPURA_WIRE_COMPOSITE=1` — the
//! wire's data buffer is the composite (reg_mr → cuMemHostRegister
//! DEVICEMAP) — and the GPU touches the SAME pages the NIC DMAs:
//!
//!   coord            --world N --port P
//!   rank gate        --rank R --world N --coord H:P [--elems E] [--seed S]
//!
//! Legs (each rank, gate mode):
//!   ALLOC — the wire bind itself: every collective I/O buffer carries a
//!           live device pointer (composite_ptrs() must be Some).
//!   COH-R — the rank's SM kernel writes the collective INPUT into the
//!           wire's data buffer (device VA); the NIC then ships those
//!           pages in run_allreduce. Broken SM→NIC coherence would
//!           poison the collective; the bit-exact reference check
//!           catches it.
//!   COH-F — after the collective the data buffer holds bytes the
//!           PEER's NIC DMA'd in; an SM kernel checksums the buffer and
//!           must match the CPU checksum of the same bytes.
//!   SM-CPU — the CPU's post-fill readback of the SM-written pattern
//!           (the third accessor of the composite, checked for free by
//!           the fill verification).
//!
//!   ZCP-A2A — ROUND 34: an SM kernel writes an a2a frame's payload
//!           straight into the wire's SEND slot (the composite dev VA);
//!           the wire ships those pages and the PEER's frame_parse
//!           must see the SM-written bytes bit-exact (the zero-copy
//!           send path's kernel-written coherence, at the wire level).
//!
//! Prints `COH_RANK_OK ...` / exits nonzero on any leg failing.

use tp_ring::alltoall::{A2A_MAGIC, FRAME_HEAD};
use tp_ring::bootstrap;
use tp_ring::driver::{run_allreduce, RingCtx, RingWire};
use tp_ring::reference::ring_reference;
use tp_ring::schedule::RingConfig;
use tp_ring::uvwire::UvWire;

// ---- CUDA driver API via dlopen (the tp-uv-gpu precedent) ------------------

#[allow(clippy::type_complexity)]
struct Cu {
    init: unsafe extern "C" fn(i32) -> i32,
    device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    primary_ctx_retain: unsafe extern "C" fn(*mut u64, i32) -> i32,
    ctx_set_current: unsafe extern "C" fn(u64) -> i32,
    mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
    memcpy_dtoh: unsafe extern "C" fn(*mut u8, u64, usize) -> i32,
    module_load_data: unsafe extern "C" fn(*mut u64, *const u8) -> i32,
    module_get_function: unsafe extern "C" fn(*mut u64, u64, *const u8) -> i32,
    launch_kernel: unsafe extern "C" fn(
        u64, u32, u32, u32, u32, u32, u32, u32, u64, *mut *mut u8, *mut *mut u8,
    ) -> i32,
    stream_sync: unsafe extern "C" fn(u64) -> i32,
}

unsafe impl Send for Cu {}
unsafe impl Sync for Cu {}

fn cu_check(rc: i32, what: &str) {
    if rc != 0 {
        panic!("CUDA driver error {what}: rc={rc}");
    }
}

fn cu_open() -> Cu {
    unsafe {
        extern "C" {
            fn dlopen(path: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
            fn dlsym(handle: *mut std::ffi::c_void, name: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        }
        let lib = dlopen(b"libcuda.so.1\0".as_ptr().cast(), 2);
        assert!(!lib.is_null(), "dlopen libcuda.so.1 failed");
        let mut sym = |names: &[&str]| -> *mut std::ffi::c_void {
            for n in names {
                let c = std::ffi::CString::new(*n).unwrap().into_raw();
                let p = dlsym(lib, c);
                drop(std::ffi::CString::from_raw(c));
                if !p.is_null() {
                    return p;
                }
            }
            panic!("dlsym {names:?} failed");
        };
        let cu = Cu {
            init: std::mem::transmute(sym(&["cuInit"])),
            device_get: std::mem::transmute(sym(&["cuDeviceGet"])),
            primary_ctx_retain: std::mem::transmute(sym(&["cuDevicePrimaryCtxRetain_v2", "cuDevicePrimaryCtxRetain"])),
            ctx_set_current: std::mem::transmute(sym(&["cuCtxSetCurrent_v2", "cuCtxSetCurrent"])),
            mem_alloc: std::mem::transmute(sym(&["cuMemAlloc_v2", "cuMemAlloc"])),
            memcpy_dtoh: std::mem::transmute(sym(&["cuMemcpyDtoH_v2", "cuMemcpyDtoH"])),
            module_load_data: std::mem::transmute(sym(&["cuModuleLoadData"])),
            module_get_function: std::mem::transmute(sym(&["cuModuleGetFunction"])),
            launch_kernel: std::mem::transmute(sym(&["cuLaunchKernel"])),
            stream_sync: std::mem::transmute(sym(&["cuStreamSynchronize"])),
        };
        cu_check((cu.init)(0), "cuInit");
        cu
    }
}

/// fillpat: one thread writes (k + 8i) + (rank << 24) at byte offset 8i
/// of `buf` — the collective input pattern, rank-tagged (finite f32s in
/// both halves: high word stays 0, low word < 2^30).
/// sum64: one thread sums n u64 cells of `buf` into `out`.
const PTX: &str = r#"
.version 8.0
.target sm_90
.address_size 64
.visible .entry fillpat(
  .param .u64 buf,
  .param .u32 n,
  .param .u64 k,
  .param .u32 rank
)
{
  .reg .b64 %rb, %ri, %rn64, %rk, %v, %rr;
  .reg .u32 %rn, %rr32;
  .reg .pred %p;
  ld.param.u64 %rb, [buf];
  ld.param.u32 %rn, [n];
  ld.param.u64 %rk, [k];
  ld.param.u32 %rr32, [rank];
  cvt.u64.u32 %rr, %rr32;
  cvt.u64.u32 %rn64, %rn;
  mul.lo.u64 %rr, %rr, 16777216;
  mov.u64 %ri, 0;
LOOP:
  setp.ge.u64 %p, %ri, %rn64;
  @%p bra DONE;
  add.u64 %v, %rk, %ri;
  add.u64 %v, %v, %rr;
  st.global.u64 [%rb], %v;
  add.u64 %rb, %rb, 8;
  add.u64 %ri, %ri, 8;
  bra LOOP;
DONE:
  ret;
}
.visible .entry sum64(
  .param .u64 buf,
  .param .u64 out,
  .param .u32 n
)
{
  .reg .b64 %rb, %ro, %ri, %rs, %rn64, %tmp;
  .reg .u32 %rn;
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
"#;

struct Gpu {
    cu: Cu,
    out: u64,
    f_fill: u64,
    f_sum: u64,
}

impl Gpu {
    fn new() -> Gpu {
        let cu = cu_open();
        let mut dev = 0i32;
        cu_check(unsafe { (cu.device_get)(&mut dev, 0) }, "cuDeviceGet");
        // THE PRODUCTION SHAPE (round 33 blocker fix): RETAIN the PRIMARY
        // context — the SAME context the wire's composite registration and
        // (in the engine) cuda-core use. A second cuCtxCreate'd context is
        // what poisoned the pre-tip composed flow; one ctx per process, and
        // every dlopen'd symbol bound _v2-FIRST (the unversioned legacy
        // entry points fail rc=201 under the primary on this stack).
        let mut ctx = 0u64;
        cu_check(unsafe { (cu.primary_ctx_retain)(&mut ctx, dev) }, "cuDevicePrimaryCtxRetain");
        cu_check(unsafe { (cu.ctx_set_current)(ctx) }, "cuCtxSetCurrent");
        let mut out = 0u64;
        cu_check(unsafe { (cu.mem_alloc)(&mut out, 8) }, "cuMemAlloc(out)");
        let mut module = 0u64;
        let image = format!("{PTX}\0");
        cu_check(unsafe { (cu.module_load_data)(&mut module, image.as_ptr()) }, "cuModuleLoadData");
        let mut f_fill = 0u64;
        let mut f_sum = 0u64;
        cu_check(unsafe { (cu.module_get_function)(&mut f_fill, module, b"fillpat\0".as_ptr()) }, "GetFunction(fillpat)");
        cu_check(unsafe { (cu.module_get_function)(&mut f_sum, module, b"sum64\0".as_ptr()) }, "GetFunction(sum64)");
        Gpu { cu, out, f_fill, f_sum }
    }

    /// COH-R producer: the SM writes the input pattern straight into the
    /// wire's composite data buffer. `bytes` must be 8-aligned; the
    /// kernel fills `cells = bytes/8` u64 cells.
    fn fill_pattern(&self, dev_buf: u64, bytes: usize, k: u64, rank: u32) {
        assert_eq!(bytes % 8, 0);
        let n = bytes as u32;
        let mut params: [*mut u8; 4] = [
            &dev_buf as *const u64 as *mut u8,
            &n as *const u32 as *mut u8,
            &k as *const u64 as *mut u8,
            &rank as *const u32 as *mut u8,
        ];
        cu_check(
            unsafe {
                (self.cu.launch_kernel)(
                    self.f_fill, 1, 1, 1, 1, 1, 1, 0, 0, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel(fillpat)",
        );
        // the coherence fence (the round-32 protocol: cuStreamSynchronize
        // on the writer before the NIC reads).
        cu_check(unsafe { (self.cu.stream_sync)(0) }, "cuStreamSynchronize");
    }

    /// COH-F consumer: the SM checksums the wire's composite data buffer
    /// (bytes the peer's NIC DMA'd in). Returns the u64 sum.
    fn sum(&self, dev_buf: u64, bytes: usize) -> u64 {
        assert_eq!(bytes % 8, 0);
        let n = bytes as u32;
        let mut params: [*mut u8; 3] = [
            &dev_buf as *const u64 as *mut u8,
            &self.out as *const u64 as *mut u8,
            &n as *const u32 as *mut u8,
        ];
        cu_check(
            unsafe {
                (self.cu.launch_kernel)(
                    self.f_sum, 1, 1, 1, 1, 1, 1, 0, 0, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel(sum64)",
        );
        cu_check(unsafe { (self.cu.stream_sync)(0) }, "cuStreamSynchronize");
        let mut v = [0u8; 8];
        cu_check(
            unsafe { (self.cu.memcpy_dtoh)(v.as_mut_ptr(), self.out, 8) },
            "DtoH(out)",
        );
        u64::from_le_bytes(v)
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut world = 0u32;
    let mut rank = 0u32;
    let mut elems = 4096usize;
    let mut seed: u64 = 0x00C0_FFEE;
    let mut coord = String::new();
    let mut mode = String::new();
    let mut port: u16 = 7334;
    let mut i = 0;
    while i < argv.len() {
        let arg = &argv[i];
        let mut take = |i: &mut usize| -> String {
            *i += 1;
            argv[*i].clone()
        };
        match arg.as_str() {
            "coord" => mode = "coord".into(),
            "gate" => mode = "rank".into(),
            "--world" | "-n" => world = take(&mut i).parse().unwrap(),
            "--rank" | "-r" => rank = take(&mut i).parse().unwrap(),
            "--elems" => elems = take(&mut i).parse().unwrap(),
            "--seed" => seed = take(&mut i).parse().unwrap(),
            "--coord" => coord = take(&mut i),
            "--port" => port = take(&mut i).parse().unwrap(),
            other => panic!("unknown arg {other:?}"),
        }
        i += 1;
    }
    if mode == "coord" {
        assert!(world >= 2, "coord needs --world >= 2");
        bootstrap::coordinator(world as usize, port).expect("coordinator");
        return;
    }
    assert_eq!(mode, "rank", "usage: tp-uv-coh coord | rank gate --rank R --world N --coord H:P");
    assert!(!coord.is_empty(), "--coord host:port required");
    assert_eq!(
        std::env::var("TEMPURA_WIRE_COMPOSITE").as_deref(),
        Ok("1"),
        "tp-uv-coh requires TEMPURA_WIRE_COMPOSITE=1 (the round's delta)"
    );

    let seg_elems = 1024usize.min(elems);
    let slots = 4usize;
    let cfg = RingConfig { rank, world, elems, seg_elems, slots };
    cfg.validate();
    // ROUND 34: bind the A2A machinery too — the ZCP-A2A leg exercises
    // the a2a send path (the ring legs below are unchanged code paths;
    // the two protocols share the QPs with disjoint tag spaces).
    let a2a_row_elems = 8usize;
    let a2a = tp_ring::alltoall::A2aConfig {
        rank,
        world,
        max_rows: 1,
        row_elems: a2a_row_elems,
        seg_bytes: 1024,
        slots: 4,
    };
    a2a.validate();

    let mut wire = UvWire::bind_a2a(&cfg, &a2a, &coord).expect("bind_a2a");
    let ptrs = wire
        .composite_ptrs()
        .expect("ALLOC leg FAILED: wire buffers carry no composite dev ptrs");
    println!(
        "COH_ALLOC rank={rank} data_dev={:#x} stage_dev={:#x} stage_bytes={}",
        ptrs.data, ptrs.stage, ptrs.stage_bytes
    );

    let gpu = Gpu::new();
    let bytes = elems * 4;
    assert_eq!(bytes % 8, 0, "--elems must make the data buffer 8-byte aligned");

    // ---- COH-R: the SM writes the collective input -------------------
    // pattern cell i (u64) = seed + 8i + (rank << 24); the low f32 and
    // high f32 of each cell are the two elements' bit patterns.
    let inputs: Vec<Vec<f32>> = (0..world)
        .map(|r| {
            (0..elems)
                .map(|e| {
                    let cell = e / 2;
                    let v = seed + 8 * cell as u64 + ((r as u64) << 24);
                    let half = e % 2;
                    let b = if half == 0 {
                        (v & 0xFFFF_FFFF) as u32
                    } else {
                        (v >> 32) as u32
                    };
                    f32::from_bits(b)
                })
                .collect()
        })
        .collect();
    gpu.fill_pattern(ptrs.data, bytes, seed, rank);
    // SM→CPU leg: the CPU must read back exactly what the SM wrote.
    {
        let got = wire.snapshot_data().expect("snapshot");
        let want = &inputs[rank as usize];
        for k in 0..want.len() {
            assert_eq!(
                got[k].to_bits(),
                want[k].to_bits(),
                "SM-CPU leg FAILED at element {k}: the CPU readback of the SM-written pattern diverged"
            );
        }
        println!("COH_SMCPU rank={rank} PASS ({} elems)", want.len());
    }

    // ---- the collective over SM-written pages ------------------------
    let expected = ring_reference(&inputs);
    let mut rctx = RingCtx::default();
    let stats = run_allreduce(&mut wire, &cfg, &mut rctx).expect("collective");
    let got = wire.snapshot_data().expect("snapshot");
    let exp = &expected[rank as usize];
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
    assert_eq!(mismatches, 0, "COH-R leg FAILED (rank {rank}): the collective over SM-written pages diverged, first={first:?}");
    println!(
        "COH_R rank={rank} PASS — the NIC shipped SM-written pages bit-exact (segments={})",
        stats.segments_sent
    );

    // ---- COH-F: the SM checksums the peer-NIC-written bytes -----------
    let sm_sum = gpu.sum(ptrs.data, bytes);
    let cpu_sum: u64 = got
        .chunks(2)
        .map(|c| {
            let lo = c[0].to_bits() as u64;
            let hi = c.get(1).map(|x| x.to_bits() as u64).unwrap_or(0);
            (hi << 32) | lo
        })
        .fold(0u64, |a, v| a.wrapping_add(v));
    assert_eq!(
        sm_sum, cpu_sum,
        "COH-F leg FAILED (rank {rank}): the SM checksum of the NIC-written bytes diverged"
    );
    println!("COH_F rank={rank} PASS — SM sum {sm_sum:#x} == CPU sum of the peer-written pages");

    // ---- ZCP-A2A (round 34): the SM writes an a2a frame's payload
    // rows straight into the wire's SEND slot (the composite dev VA),
    // the wire ships those pages, the peer's frame_parse must see the
    // SM-written bytes bit-exact — the production send-path's
    // kernel-written coherence, at the wire level. Frame: ids=[rank],
    // rows = 8 f32s = 4 u64 pattern cells.
    let other = (rank + 1) % world;
    let zcp_seed = seed ^ 0x2A2A;
    let zcp_rows = |r: u32| -> Vec<f32> {
        (0..a2a_row_elems)
            .map(|e| {
                let cell = e / 2;
                let v = zcp_seed + 8 * cell as u64 + ((r as u64) << 24);
                let b = if e % 2 == 0 {
                    (v & 0xFFFF_FFFF) as u32
                } else {
                    (v >> 32) as u32
                };
                f32::from_bits(b)
            })
            .collect::<Vec<f32>>()
    };
    let flen = FRAME_HEAD + 4 + a2a_row_elems * 4;
    let reserved = wire
        .a2a_reserve_send(other, flen)
        .expect("ZCP-A2A reserve");
    let segs = wire.a2a_reserved_segs(&reserved);
    assert_eq!(segs.len(), 1, "the 64-B frame is one payload slot");
    let seg = segs[0];
    assert_ne!(seg.dev, 0, "ZCP-A2A requires the composite send slot dev VA");
    {
        // frame header + ids (the CPU accessor of the same pages)
        let meta: u64 = 0x7A2A;
        let b = unsafe { std::slice::from_raw_parts_mut(seg.host, seg.len) };
        b[0..8].copy_from_slice(&A2A_MAGIC.to_le_bytes());
        b[8..16].copy_from_slice(&meta.to_le_bytes());
        b[16..24].copy_from_slice(&((a2a_row_elems as u64) * 4).to_le_bytes());
        b[24..28].copy_from_slice(&1u32.to_le_bytes());
        b[28..32].copy_from_slice(&rank.to_le_bytes());
        // rows: the SM writes bytes [32..64) via the dev VA
        gpu.fill_pattern(seg.dev + 32, a2a_row_elems * 4, zcp_seed, rank);
        // SM-CPU coherence of the send slot itself (the third accessor)
        let want = zcp_rows(rank);
        for e in 0..a2a_row_elems {
            let got = f32::from_le_bytes(b[32 + e * 4..36 + e * 4].try_into().unwrap());
            assert_eq!(
                got.to_bits(),
                want[e].to_bits(),
                "ZCP-A2A SM-CPU leg FAILED at row element {e}"
            );
        }
    }
    wire.a2a_post_reserved(reserved).expect("ZCP-A2A post");
    // receive the peer's SM-written frame (A2aWire::poll, fully
    // qualified — RingWire::flush_grace below must stay unambiguous)
    let got = loop {
        match tp_ring::alltoall::A2aWire::poll(&mut wire).expect("ZCP-A2A poll") {
            Some(m) => break m,
            None => std::hint::spin_loop(),
        }
    };
    assert_eq!(got.src, other, "the peer's a2a frame");
    assert_eq!(got.meta, 0x7A2A);
    assert_eq!(got.ids, vec![other]);
    let want_peer = zcp_rows(other);
    for e in 0..a2a_row_elems {
        assert_eq!(
            got.rows[e].to_bits(),
            want_peer[e].to_bits(),
            "ZCP-A2A leg FAILED: the SM-written send-slot bytes diverged on the peer side (element {e})"
        );
    }
    println!(
        "ZCP_A2A rank={rank} PASS — the SM-written a2a send slot crossed the fabric bit-exact (send_fwd dev={:#x})",
        seg.dev
    );

    let _ = wire.flush_grace(2000);
    println!("COH_RANK_OK rank={rank} world={world} elems={elems} legs=alloc,smcpu,coh-r,coh-f,zcp-a2a");
}
