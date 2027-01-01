//! #50 rung 2 — the cuMemHostRegister(DEVICEMAP) ladder probe.
//!
//! The full-range registration of the GGUF mmap failed rc=1 on the GB10;
//! this probe isolates WHY by laddening the registration size over the
//! REAL GGUF mmap (64 MB .. full) plus an anon-malloc control, all with
//! system-page alignment. Prints the rc per rung.
//!
//! Usage: nemo_reg_probe <model.gguf>

use std::ffi::CString;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gguf = args.get(1).expect("usage: nemo_reg_probe <model.gguf>");
    let lib = unsafe {
        let name = CString::new("libcuda.so.1").unwrap();
        libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL)
    };
    assert!(!lib.is_null(), "dlopen libcuda failed");
    macro_rules! sym2 {
        ($t:ty, [$($n:literal),+]) => {{
            let mut found: Option<$t> = None;
            $(
                if found.is_none() {
                    let c = CString::new($n).unwrap();
                    let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
                    if !p.is_null() {
                        found = Some(unsafe { std::mem::transmute::<*mut libc::c_void, $t>(p) });
                    }
                }
            )+
            found.expect("dlsym failed for all spellings")
        }};
    }
    let host_register: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32 = sym2!(
        unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
        ["cuMemHostRegister_v2", "cuMemHostRegister"]
    );
    let host_unregister: unsafe extern "C" fn(*mut std::ffi::c_void) -> i32 = sym2!(
        unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
        ["cuMemHostUnregister", "cuMemHostUnregister_v2"]
    );
    let get_dev_ptr: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32 = sym2!(
        unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
        ["cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer"]
    );
    let retain: unsafe extern "C" fn(*mut u64, i32) -> i32 = sym2!(
        unsafe extern "C" fn(*mut u64, i32) -> i32,
        ["cuDevicePrimaryCtxRetain_v2", "cuDevicePrimaryCtxRetain"]
    );
    let setcur: unsafe extern "C" fn(u64) -> i32 = sym2!(
        unsafe extern "C" fn(u64) -> i32,
        ["cuCtxSetCurrent_v2", "cuCtxSetCurrent"]
    );
    let cu_init: unsafe extern "C" fn(u32) -> i32 =
        sym2!(unsafe extern "C" fn(u32) -> i32, ["cuInit"]);
    let rc = unsafe { cu_init(0) };
    println!("cuInit rc={rc}");
    let mut ctx = 0u64;
    let rc = unsafe { retain(&mut ctx, 0) };
    println!("primary_ctx_retain rc={rc}");
    let rc = unsafe { setcur(ctx) };
    println!("ctx_set_current rc={rc}");

    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    println!("system page size: {page}");

    // -- the anon-malloc control -------------------------------------------
    let anon = vec![0u8; 64 << 20];
    let rc = unsafe {
        host_register(
            (anon.as_ptr() as usize & !(page - 1)) as *mut std::ffi::c_void,
            64 << 20,
            0x2,
        )
    };
    println!("anon malloc 64 MB: rc={rc}");
    if rc == 0 {
        let mut dptr = 0u64;
        let r2 = unsafe { get_dev_ptr(&mut dptr, anon.as_ptr() as *mut _, 0) };
        println!("  anon dev ptr rc={r2} dptr={dptr:#x}");
        // read through the device pointer? not here -- just the registration
        let _ = unsafe { host_unregister(anon.as_ptr() as *mut _) };
    }

    // -- the GGUF mmap ladder ------------------------------------------------
    let file = std::fs::File::open(gguf).expect("open gguf");
    let len = file.metadata().unwrap().len() as usize;
    let map = unsafe { memmap2::MmapOptions::new().map(&file).expect("mmap gguf") };
    println!("gguf {len} bytes mmapped ({} GiB)", len >> 30);
    // touch a page to fault it in (tmpfs pages are present already)
    let data = &map[..];
    let _ = data[len / 2];

    for frac_gb in [1u64 >> 6, 1, 4, 16, 32, (len >> 30) as u64] {
        let want = ((frac_gb << 30) as usize).min(len);
        let start = (data.as_ptr() as usize & !(page - 1)) as *mut std::ffi::c_void;
        let reg_len = (want + page - 1) & !(page - 1);
        let rc = unsafe { host_register(start, reg_len, 0x2) };
        println!(
            "gguf mmap {reg_len} bytes ({:.1} GiB): rc={rc}",
            reg_len as f64 / (1 << 30) as f64
        );
        if rc == 0 {
            let mut dptr = 0u64;
            let r2 = unsafe { get_dev_ptr(&mut dptr, start, 0) };
            println!("  dev ptr rc={r2} dptr={dptr:#x}");
            let _ = unsafe { host_unregister(start) };
            println!("  unregistered rc ok");
        }
    }

    // -- the HMM path: UNREGISTERED host VA as device pointer ----------------
    // GB10 unified memory may fault host pages in on SM access without any
    // registration. cuMemHostGetDevicePointer on unregistered memory returns
    // the host VA itself when the architecture supports it.
    let mut dptr = 0u64;
    let rc = unsafe { get_dev_ptr(&mut dptr, data.as_ptr() as *mut _, 0) };
    println!(
        "HMM: get_dev_ptr(raw mmap ptr) rc={rc} dptr={dptr:#x} (host ptr {:#x})",
        data.as_ptr() as usize
    );
    if rc == 0 && dptr != 0 {
        // read through the device VA with cuMemcpyDtoH -- if HMM works, the
        // bytes come back identical
        let memcpy_dtoh: unsafe extern "C" fn(*mut std::ffi::c_void, u64, usize) -> i32 = sym2!(
            unsafe extern "C" fn(*mut std::ffi::c_void, u64, usize) -> i32,
            ["cuMemcpyDtoH_v2", "cuMemcpyDtoH"]
        );
        let mut buf = vec![0u8; 4096];
        let t0 = std::time::Instant::now();
        let rc = unsafe { memcpy_dtoh(buf.as_mut_ptr() as *mut _, dptr, 4096) };
        println!(
            "HMM: cuMemcpyDtoH rc={rc} in {:.1?}; bytes match: {}",
            t0.elapsed(),
            buf == data[..4096]
        );
        // timing probe: 1 GiB D2H through the raw VA (the bandwidth class)
        let mut big = vec![0u8; 1 << 30];
        let t1 = std::time::Instant::now();
        let rc = unsafe { memcpy_dtoh(big.as_mut_ptr() as *mut _, dptr, 1 << 30) };
        println!(
            "HMM: 1 GiB D2H rc={rc} in {:.2?} ({:.1} GB/s)",
            t1.elapsed(),
            (1u64 << 30) as f64 / 1024.0 / t1.elapsed().as_secs_f64()
        );
    }
}
