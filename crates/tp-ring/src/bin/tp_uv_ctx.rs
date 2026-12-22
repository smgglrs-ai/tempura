//! `tp-uv-ctx` — ROUND 33 blocker: the CONTEXT RECONCILIATION MATRIX.
//!
//! The merge battery's proven contradiction: `cuMemHostRegister` succeeds
//! but `cuMemHostGetDevicePointer` returns rc=201 under a RETAINED PRIMARY
//! context, while the identical sequence works under a `cuCtxCreate`d
//! context — and cuda-core (which retains the primary) cannot coexist with
//! a second created context (DriverError(2)). One process per leg (context
//! state is process-global; legs are NOT combinable):
//!
//!   primary              — retain primary → set current → register → getptr
//!                          (the rc=201 repro, the regression e49f0e9 arm)
//!   primary-active       — same, but the primary is ACTIVATED first
//!                          (cuMemAlloc + free) — the lazy-init hypothesis
//!   primary-kernel       — same, but activated by a real kernel launch
//!   created              — cuCtxCreate → register → getptr (the COH-probe
//!                          arm, expected OK — the standalone gate's shape)
//!   created-then-primary — created ctx alive, then cuda-core's exact
//!                          sequence: retain primary → alloc (the
//!                          DriverError(2) attribution hunt)
//!   primary-then-created — primary retained first, then create → register
//!                          → getptr under the created ctx
//!   optb                 — cuda-core's own direction: primary →
//!                          cuMemHostAlloc(DEVICEMAP) → getptr (under the
//!                          primary) → ibv reg_mr on the CUDA-allocated
//!                          pages (OPTION B's viability, both halves)
//!
//! Every leg prints `CTXLEG <name> <key>=<value>` lines and a final
//! `CTXLEG_OK <name>` / `CTXLEG_FAIL <name> <why>`.
//!
//! Zero deps: CUDA via runtime dlopen (the tp-uv-gpu precedent); the optb
//! leg opens the uverbs device for reg_mr.

use tp_ring::uverbs;

#[allow(clippy::type_complexity)]
struct Cu {
    init: unsafe extern "C" fn(i32) -> i32,
    device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    primary_ctx_retain: unsafe extern "C" fn(*mut u64, i32) -> i32,
    primary_ctx_release: unsafe extern "C" fn(i32) -> i32,
    ctx_create: unsafe extern "C" fn(*mut u64, u32, i32) -> i32,
    ctx_set_current: unsafe extern "C" fn(u64) -> i32,
    ctx_get_current: unsafe extern "C" fn(*mut u64) -> i32,
    mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
    mem_free: unsafe extern "C" fn(u64) -> i32,
    host_alloc: unsafe extern "C" fn(*mut u64, usize, u32) -> i32,
    host_register: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
    host_unregister: unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
    host_get_device_ptr: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
    module_load_data: unsafe extern "C" fn(*mut u64, *const u8) -> i32,
    module_get_function: unsafe extern "C" fn(*mut u64, u64, *const u8) -> i32,
    launch_kernel: unsafe extern "C" fn(
        u64, u32, u32, u32, u32, u32, u32, u32, u64, *mut *mut u8, *mut *mut u8,
    ) -> i32,
    stream_sync: unsafe extern "C" fn(u64) -> i32,
}

unsafe impl Send for Cu {}
unsafe impl Sync for Cu {}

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
        macro_rules! tfn2 {
            ($ty:ty, [$($n:expr),+]) => {
                std::mem::transmute::<*mut std::ffi::c_void, $ty>(sym(&[$($n),+]))
            };
        }
        let cu = Cu {
            init: tfn2!(unsafe extern "C" fn(i32) -> i32, ["cuInit"]),
            device_get: tfn2!(unsafe extern "C" fn(*mut i32, i32) -> i32, ["cuDeviceGet"]),
            primary_ctx_retain: tfn2!(
                unsafe extern "C" fn(*mut u64, i32) -> i32,
                ["cuDevicePrimaryCtxRetain_v2", "cuDevicePrimaryCtxRetain"]
            ),
            primary_ctx_release: tfn2!(
                unsafe extern "C" fn(i32) -> i32,
                ["cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"]
            ),
            ctx_create: tfn2!(
                unsafe extern "C" fn(*mut u64, u32, i32) -> i32,
                ["cuCtxCreate_v4", "cuCtxCreate_v2", "cuCtxCreate"]
            ),
            ctx_set_current: tfn2!(
                unsafe extern "C" fn(u64) -> i32,
                ["cuCtxSetCurrent_v2", "cuCtxSetCurrent"]
            ),
            ctx_get_current: tfn2!(
                unsafe extern "C" fn(*mut u64) -> i32,
                ["cuCtxGetCurrent_v2", "cuCtxGetCurrent"]
            ),
            mem_alloc: tfn2!(
                unsafe extern "C" fn(*mut u64, usize) -> i32,
                ["cuMemAlloc_v2", "cuMemAlloc"]
            ),
            mem_free: tfn2!(unsafe extern "C" fn(u64) -> i32, ["cuMemFree_v2", "cuMemFree"]),
            host_alloc: tfn2!(
                unsafe extern "C" fn(*mut u64, usize, u32) -> i32,
                ["cuMemHostAlloc_v2", "cuMemHostAlloc"]
            ),
            host_register: tfn2!(
                unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
                ["cuMemHostRegister_v2", "cuMemHostRegister"]
            ),
            host_unregister: tfn2!(
                unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
                ["cuMemHostUnregister_v2", "cuMemHostUnregister"]
            ),
            host_get_device_ptr: tfn2!(
                unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
                ["cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer"]
            ),
            module_load_data: tfn2!(
                unsafe extern "C" fn(*mut u64, *const u8) -> i32,
                ["cuModuleLoadData"]
            ),
            module_get_function: tfn2!(
                unsafe extern "C" fn(*mut u64, u64, *const u8) -> i32,
                ["cuModuleGetFunction"]
            ),
            launch_kernel: tfn2!(
                unsafe extern "C" fn(
                    u64, u32, u32, u32, u32, u32, u32, u32, u64, *mut *mut u8, *mut *mut u8,
                ) -> i32,
                ["cuLaunchKernel"]
            ),
            stream_sync: tfn2!(unsafe extern "C" fn(u64) -> i32, ["cuStreamSynchronize"]),
        };
        let rc = (cu.init)(0);
        assert_eq!(rc, 0, "cuInit rc={rc}");
        cu
    }
}

/// A trivial one-thread kernel: out[0] = in[0] + 1 — enough to ACTIVATE a
/// context (module load + launch + sync).
const PTX: &str = r#"
.version 8.0
.target sm_90
.address_size 64
.visible .entry bump(
  .param .u64 buf
)
{
  .reg .b64 %rb;
  .reg .u32 %v;
  ld.param.u64 %rb, [buf];
  ld.global.u32 %v, [%rb];
  add.u32 %v, %v, 1;
  st.global.u32 [%rb], %v;
  ret;
}
"#;

struct Leg {
    cu: Cu,
    dev: i32,
    name: &'static str,
}

impl Leg {
    fn new(name: &'static str) -> Leg {
        let cu = cu_open();
        let mut dev = 0i32;
        let rc = unsafe { (cu.device_get)(&mut dev, 0) };
        assert_eq!(rc, 0, "cuDeviceGet rc={rc}");
        Leg { cu, dev, name }
    }
    fn say(&self, key: &str, val: impl std::fmt::Display) {
        println!("CTXLEG {} {}={}", self.name, key, val);
    }
    /// retain primary, set current. Returns (ctx, rc).
    fn primary(&self) -> (u64, i32) {
        let mut ctx = 0u64;
        let rc = unsafe { (self.cu.primary_ctx_retain)(&mut ctx, self.dev) };
        self.say("primary_retain_rc", rc);
        if rc == 0 {
            let rc = unsafe { (self.cu.ctx_set_current)(ctx) };
            self.say("primary_set_current_rc", rc);
        }
        (ctx, rc)
    }
    /// create a ctx, set current. Returns (ctx, rc).
    fn created(&self) -> (u64, i32) {
        let mut ctx = 0u64;
        let rc = unsafe { (self.cu.ctx_create)(&mut ctx, 0, self.dev) };
        self.say("ctx_create_rc", rc);
        if rc == 0 {
            let rc = unsafe { (self.cu.ctx_set_current)(ctx) };
            self.say("ctx_set_current_rc", rc);
        }
        (ctx, rc)
    }
    /// the composite sequence on a page-aligned host buffer:
    /// cuMemHostRegister(DEVICEMAP) → cuMemHostGetDevicePointer.
    /// Prints every rc; returns Ok(devptr) when BOTH succeed.
    fn register_getptr(&self, buf: *mut u8, len: usize) -> Result<u64, String> {
        let rc = unsafe { (self.cu.host_register)(buf as *mut _, len, 0x2) };
        self.say("host_register_rc", rc);
        if rc != 0 {
            return Err(format!("cuMemHostRegister rc={rc}"));
        }
        let mut dp = 0u64;
        let rc = unsafe { (self.cu.host_get_device_ptr)(&mut dp, buf as *mut _, 0) };
        self.say("get_device_ptr_rc", rc);
        self.say("dev_ptr", format!("{dp:#x}"));
        if rc != 0 || dp == 0 {
            return Err(format!("cuMemHostGetDevicePointer rc={rc} dp={dp:#x}"));
        }
        Ok(dp)
    }
    /// activate the CURRENT context via cuMemAlloc + free.
    fn activate_alloc(&self) -> i32 {
        let mut d = 0u64;
        let rc = unsafe { (self.cu.mem_alloc)(&mut d, 8) };
        self.say("activate_alloc_rc", rc);
        if rc == 0 {
            let rc = unsafe { (self.cu.mem_free)(d) };
            self.say("activate_free_rc", rc);
        }
        rc
    }
    /// activate the CURRENT context via a real kernel launch.
    fn activate_kernel(&self) -> i32 {
        let mut d = 0u64;
        let rc = unsafe { (self.cu.mem_alloc)(&mut d, 8) };
        if rc != 0 {
            self.say("activate_kernel_alloc_rc", rc);
            return rc;
        }
        let mut module = 0u64;
        let image = format!("{PTX}\0");
        let rc = unsafe { (self.cu.module_load_data)(&mut module, image.as_ptr()) };
        self.say("activate_module_rc", rc);
        if rc != 0 {
            return rc;
        }
        let mut f = 0u64;
        let rc = unsafe { (self.cu.module_get_function)(&mut f, module, b"bump\0".as_ptr()) };
        self.say("activate_getfn_rc", rc);
        if rc != 0 {
            return rc;
        }
        let mut params: [*mut u8; 1] = [&d as *const u64 as *mut u8];
        let rc = unsafe {
            (self.cu.launch_kernel)(
                f, 1, 1, 1, 1, 1, 1, 0, 0, params.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        self.say("activate_launch_rc", rc);
        if rc != 0 {
            return rc;
        }
        let rc = unsafe { (self.cu.stream_sync)(0) };
        self.say("activate_sync_rc", rc);
        rc
    }
    fn host_buf(len: usize) -> (*mut u8, usize) {
        // page-aligned, zeroed — the wire's page_backing shape.
        let page = tp_ring::uverbs::page_size();
        let padded = len.div_ceil(page) * page;
        let layout = std::alloc::Layout::from_size_align(padded, page).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        (ptr, padded)
    }
}

fn main() {
    let name = std::env::args().nth(1).unwrap_or_default();
    let static_names = [
        "primary",
        "primary-active",
        "primary-kernel",
        "created",
        "created-then-primary",
        "primary-then-created",
        "optb",
    ];
    let name: &'static str = static_names
        .iter()
        .find(|n| **n == name)
        .copied()
        .unwrap_or_else(|| {
            eprintln!(
                "usage: tp-uv-ctx {}",
                static_names.join("|")
            );
            std::process::exit(2);
        });
    let leg = Leg::new(name);
    let r = match name {
        "primary" => {
            let (_ctx, rc) = leg.primary();
            if rc != 0 {
                Err(format!("primary retain rc={rc}"))
            } else {
                leg_register(&leg)
            }
        }
        "primary-active" => {
            let (_ctx, rc) = leg.primary();
            if rc != 0 {
                Err(format!("primary retain rc={rc}"))
            } else {
                leg.activate_alloc();
                leg_register(&leg)
            }
        }
        "primary-kernel" => {
            let (_ctx, rc) = leg.primary();
            if rc != 0 {
                Err(format!("primary retain rc={rc}"))
            } else {
                leg.activate_kernel();
                leg_register(&leg)
            }
        }
        "created" => {
            let (_ctx, rc) = leg.created();
            if rc != 0 {
                Err(format!("cuCtxCreate rc={rc}"))
            } else {
                leg_register(&leg)
            }
        }
        "created-then-primary" => leg_created_then_primary(&leg),
        "primary-then-created" => {
            let (_ctx, rc) = leg.primary();
            if rc != 0 {
                Err(format!("primary retain rc={rc}"))
            } else {
                let (_cctx, rc) = leg.created();
                if rc != 0 {
                    Err(format!("cuCtxCreate rc={rc}"))
                } else {
                    leg_register(&leg)
                }
            }
        }
        "optb" => leg_optb(&leg),
        _ => unreachable!(),
    };
    match r {
        Ok(()) => println!("CTXLEG_OK {name}"),
        Err(why) => {
            println!("CTXLEG_FAIL {name} {why}");
            std::process::exit(1);
        }
    }
}

fn leg_register(leg: &Leg) -> Result<(), String> {
    let (buf, len) = Leg::host_buf(2 << 20);
    let r = leg.register_getptr(buf, len);
    unsafe { (leg.cu.host_unregister)(buf as *mut _) };
    r.map(|_| ())
}

/// The pre-switch composed-flow order: the composite's created ctx FIRST
/// (the wire binds before the model loads), then cuda-core's exact
/// sequence — retain the primary, alloc under it. The DriverError(2)
/// attribution leg.
fn leg_created_then_primary(leg: &Leg) -> Result<(), String> {
    let (cctx, rc) = leg.created();
    if rc != 0 {
        return Err(format!("cuCtxCreate rc={rc}"));
    }
    // the composite registers its wire buffers under the created ctx.
    let (buf, len) = Leg::host_buf(2 << 20);
    let dp = leg.register_getptr(buf, len)?;
    let _ = dp;
    // now cuda-core: Device::new (init+get, no-op here) + primary retain.
    let (pctx, rc) = leg.primary();
    if rc != 0 {
        return Err(format!(
            "cuDevicePrimaryCtxRetain AFTER a created ctx: rc={rc} (the DriverError(2) class)"
        ));
    }
    // cuda-core allocates under the primary: switch current and alloc.
    let rc = unsafe { (leg.cu.ctx_set_current)(pctx) };
    leg.say("primary_set_current_rc2", rc);
    let mut d = 0u64;
    let rc = unsafe { (leg.cu.mem_alloc)(&mut d, 8) };
    leg.say("primary_alloc_rc", rc);
    if rc != 0 {
        return Err(format!("alloc under primary (created ctx alive): rc={rc}"));
    }
    // and: getptr under the PRIMARY for the CREATED-ctx-registered buffer.
    let mut dp2 = 0u64;
    let rc = unsafe { (leg.cu.host_get_device_ptr)(&mut dp2, buf as *mut _, 0) };
    leg.say("getptr_primary_of_created_reg_rc", rc);
    leg.say("getptr_primary_of_created_reg_dp", format!("{dp2:#x}"));
    Ok(())
}

/// OPTION B: cuda-core allocates FIRST (its own primary ctx,
/// cuMemHostAlloc(DEVICEMAP)), then the NIC registers the CUDA-allocated
/// pages (ibv reg_mr). Both halves must succeed: getptr under the primary
/// AND GUP on cuMemHostAlloc'd memory.
fn leg_optb(leg: &Leg) -> Result<(), String> {
    let (_pctx, rc) = leg.primary();
    if rc != 0 {
        return Err(format!("primary retain rc={rc}"));
    }
    let mut hp = 0u64;
    // flags: 0x02 = CU_MEMHOSTALLOC_DEVICEMAP (mapped for SM access).
    let rc = unsafe { (leg.cu.host_alloc)(&mut hp, 2 << 20, 0x2) };
    leg.say("host_alloc_rc", rc);
    if rc != 0 {
        return Err(format!("cuMemHostAlloc rc={rc}"));
    }
    let mut dp = 0u64;
    let rc = unsafe { (leg.cu.host_get_device_ptr)(&mut dp, hp as *mut _, 0) };
    leg.say("getptr_hostalloc_primary_rc", rc);
    leg.say("getptr_hostalloc_primary_dp", format!("{dp:#x}"));
    if rc != 0 || dp == 0 {
        return Err(format!("getptr under primary for cuMemHostAlloc: rc={rc} dp={dp:#x}"));
    }
    // the NIC half: ibv reg_mr on the CUDA-allocated pages.
    let dev = std::env::var("UV_DEV").unwrap_or_else(|_| "mlx5_0".into());
    let uv = uverbs::UvContext::open(&dev).map_err(|e| format!("uv open: {e}"))?;
    match uv.reg_mr(
        hp as *mut u8,
        2 << 20,
        uverbs::ACCESS_LOCAL_WRITE | uverbs::ACCESS_REMOTE_WRITE,
    ) {
        Ok((_mr, l, r)) => {
            leg.say("reg_mr_lkey", l);
            leg.say("reg_mr_rkey", r);
            Ok(())
        }
        Err(e) => Err(format!("ibv reg_mr on cuMemHostAlloc'd pages: {e:?}")),
    }
}
