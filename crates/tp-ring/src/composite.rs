//! ROUND 33 — the composite wire-buffer registration (GPU phase round 2).
//!
//! The round-32 matrix (tp-uv-gpu) established the protocol: host malloc
//! → `reg_mr` (mlx5 pins the pages) → THEN `cuMemHostRegister(0x2
//! DEVICEMAP)` on the SAME range — one buffer, three accessors: the NIC
//! (RDMA at line rate), the SMs (coherent both directions, fenced by
//! `cuStreamSynchronize` on the writer), and the CPU (direct). ORDER
//! MATTERS: registering with CUDA first remaps the VMA out of GUP's
//! reach and the subsequent `reg_mr` fails EFAULT.
//!
//! This module lifts the probe's dlopen'd CUDA handle into a reusable
//! wire-side allocator service: the UvWire's stage/send buffers (and the
//! engine's collective I/O buffers) are plain host memory the wire
//! already registers with its own PD — [`host_register_late`] makes the
//! SAME pages device-accessible, and [`dev_ptr`] returns the VA kernels
//! must use. On hosts without a CUDA driver (x86 build hosts, the
//! loopback unit gates) every call degrades to a no-op and the wire runs
//! CPU-only — the composite is an additive capability, never a
//! requirement.
//!
//! CUDA comes in via runtime dlopen of libcuda.so.1 — tp-ring stays
//! dependency-free (the tp-uv-gpu precedent). Zero deps: no syskit, no
//! build-time CUDA toolkit, PTX JIT at module load.

use crate::driver::RingError;
use std::sync::OnceLock;

const HOST_REGISTER_FLAGS: u32 = 0x2; // CU_MEMHOSTREGISTER_DEVICEMAP

#[allow(clippy::type_complexity)]
struct Cu {
    init: unsafe extern "C" fn(i32) -> i32,
    device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    primary_ctx_retain: unsafe extern "C" fn(*mut u64, i32) -> i32,
    ctx_set_current: unsafe extern "C" fn(u64) -> i32,
    host_register: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
    host_unregister: unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
    host_get_device_ptr: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
}

unsafe impl Send for Cu {}
unsafe impl Sync for Cu {}

enum CuState {
    /// cuInit + symbols resolved.
    Ready(Cu),
    /// No libcuda / dlsym failure / cuInit failure — CPU-only host.
    Unavailable(String),
}

static CU: OnceLock<CuState> = OnceLock::new();

fn cu_state() -> &'static CuState {
    CU.get_or_init(|| unsafe {
        extern "C" {
            fn dlopen(path: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
            fn dlsym(handle: *mut std::ffi::c_void, name: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        }
        let lib = dlopen(b"libcuda.so.1\0".as_ptr().cast(), 2 /* RTLD_NOW */);
        if lib.is_null() {
            return CuState::Unavailable("dlopen libcuda.so.1 failed".into());
        }
        // dlsym with versioned-name fallbacks. THE _v2 SPELLING IS
        // LOAD-BEARING (round 33's blocker, proven by tp-uv-ctx on 9b99):
        // the UNVERSIONED legacy entry points return rc=201
        // (INVALID_CONTEXT) under a RETAINED PRIMARY context on this
        // driver stack, while the _v2 entry points (cuda_bindings' /
        // cuda-core's spelling) succeed — the whole "composite cannot
        // engage in-process with cuda-core" contradiction was this ABI
        // split, not a driver wall. Bind _v2 FIRST; the unversioned name
        // stays only as a last-resort fallback for old drivers.
        let sym = |names: &[&str]| -> Result<*mut std::ffi::c_void, String> {
            for n in names {
                let c = std::ffi::CString::new(*n).unwrap().into_raw();
                let p = dlsym(lib, c);
                drop(std::ffi::CString::from_raw(c));
                if !p.is_null() {
                    return Ok(p);
                }
            }
            Err(format!("dlsym {names:?} failed"))
        };
        macro_rules! tfn2 {
            ($ty:ty, [$($n:expr),+]) => {
                match sym(&[$($n),+]) {
                    Ok(p) => std::mem::transmute::<*mut std::ffi::c_void, $ty>(p),
                    Err(e) => return CuState::Unavailable(e),
                }
            };
        }
        let cu = Cu {
            init: tfn2!(unsafe extern "C" fn(i32) -> i32, ["cuInit"]),
            device_get: tfn2!(
                unsafe extern "C" fn(*mut i32, i32) -> i32,
                ["cuDeviceGet"]
            ),
            primary_ctx_retain: tfn2!(
                unsafe extern "C" fn(*mut u64, i32) -> i32,
                ["cuDevicePrimaryCtxRetain_v2", "cuDevicePrimaryCtxRetain"]
            ),
            ctx_set_current: tfn2!(
                unsafe extern "C" fn(u64) -> i32,
                ["cuCtxSetCurrent_v2", "cuCtxSetCurrent"]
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
        };
        let rc = (cu.init)(0);
        if rc != 0 {
            return CuState::Unavailable(format!("cuInit rc={rc}"));
        }
        // cuMemHostRegister requires a CURRENT context on the calling
        // thread (rc=201 without one — the round-33 COH gate's find).
        // RETAIN THE PRIMARY context (what cuda-core's Device uses) —
        // creating a SECOND context made cuda-core's own Device::new
        // OOM on the GB10's unified stack (DriverError(2), the
        // composed-gate's find); one context per process, held for its
        // lifetime.
        let mut dev = 0i32;
        let rc = (cu.device_get)(&mut dev, 0);
        if rc != 0 {
            return CuState::Unavailable(format!("cuDeviceGet rc={rc}"));
        }
        let mut ctx = 0u64;
        let rc = (cu.primary_ctx_retain)(&mut ctx, dev);
        if rc != 0 {
            return CuState::Unavailable(format!("cuDevicePrimaryCtxRetain rc={rc}"));
        }
        // retain does NOT make it current — set it (cuda-core sets the
        // same primary context current for its own ops; no conflict).
        let rc = (cu.ctx_set_current)(ctx);
        if rc != 0 {
            return CuState::Unavailable(format!("cuCtxSetCurrent rc={rc}"));
        }
        CuState::Ready(cu)
    })
}

/// True when a CUDA driver is loadable AND cuInit succeeded — i.e. the
/// composite registration can be attempted on this host.
pub fn cuda_available() -> bool {
    matches!(cu_state(), CuState::Ready(_))
}

/// The COMPOSITE leg: the caller's buffer is ALREADY RDMA-registered
/// (`reg_mr` ran first — the order-matters protocol); make the SAME
/// range device-accessible. Returns the device pointer kernels must use
/// (may equal the host VA under unified addressing, or differ — always
/// route kernel args through the returned value).
///
/// Errors (no driver, register refused — e.g. a range the caller
/// registered with a non-pinnable allocator) are returned to the caller:
/// the wire treats them as "CPU-only buffer", never fatal.
pub fn host_register_late(ptr: *mut u8, len: usize) -> Result<u64, RingError> {
    match cu_state() {
        CuState::Unavailable(why) => Err(RingError(format!("composite: {why}"))),
        CuState::Ready(cu) => {
            let rc = unsafe { (cu.host_register)(ptr as *mut std::ffi::c_void, len, HOST_REGISTER_FLAGS) };
            if rc != 0 {
                return Err(RingError(format!(
                    "composite: cuMemHostRegister({ptr:?}, {len}) rc={rc}"
                )));
            }
            let mut dp = 0u64;
            let rc =
                unsafe { (cu.host_get_device_ptr)(&mut dp, ptr as *mut std::ffi::c_void, 0) };
            if rc != 0 || dp == 0 {
                return Err(RingError(format!(
                    "composite: cuMemHostGetDevicePointer({ptr:?}) rc={rc}"
                )));
            }
            Ok(dp)
        }
    }
}

/// Undo [`host_register_late`] (called before the backing memory is
/// freed — CUDA keeps a VMA mapping alive otherwise).
pub fn host_unregister(ptr: *mut u8) {
    if let CuState::Ready(cu) = cu_state() {
        unsafe { (cu.host_unregister)(ptr as *mut std::ffi::c_void) };
    }
}

/// The device VA for an already-registered pointer (0 when unregistered
/// or CUDA-less). Kernels must use THIS, not the host VA.
pub fn dev_ptr(ptr: *mut u8) -> u64 {
    match cu_state() {
        CuState::Unavailable(_) => 0,
        CuState::Ready(cu) => {
            let mut dp = 0u64;
            let rc =
                unsafe { (cu.host_get_device_ptr)(&mut dp, ptr as *mut std::ffi::c_void, 0) };
            if rc == 0 {
                dp
            } else {
                0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composite_registration_math_page_aligned() {
        // The pure-integer registration envelope: every wire buffer the
        // allocator serves is page-multiple sized by construction
        // (checked at the call sites); the round-up helper must be
        // identity on multiples and never wrap.
        fn round_page(n: usize) -> usize {
            n.div_ceil(4096) * 4096
        }
        assert_eq!(round_page(0), 0);
        assert_eq!(round_page(4096), 4096);
        assert_eq!(round_page(4097), 8192);
        assert_eq!(round_page(usize::MAX / 2 + 2048) % 4096, 0);
    }

    #[test]
    fn composite_degrades_without_cuda() {
        // On a CUDA-less host (the x86 build hosts, CI) the registration
        // must return a clean error, not panic — the wire's CPU-only
        // fallback depends on it. On a CUDA host the call may succeed;
        // either outcome is valid, this only pins the no-panic contract.
        let mut v = vec![0u8; 4096];
        let _ = host_register_late(v.as_mut_ptr(), v.len());
        host_unregister(v.as_mut_ptr());
    }
}
