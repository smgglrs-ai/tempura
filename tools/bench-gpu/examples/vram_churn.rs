//! Ignition-hunt churn generator (docs/status 2026-12-10f): a neighbor
//! GPU workload that repeatedly allocates, DIRTIES, and frees device
//! memory across a spread of size classes -- both the cudaMallocAsync
//! pool and raw cuMemAlloc -- so recycled pages carry identifiable
//! garbage instead of zeros. This is the environmental trigger for the
//! qwen4 prefill-ignition (stale device-memory reads: buffers whose
//! content was zero-filled only at creation, or never on the
//! capture-legal raw-alloc path).
//!
//! Yields: exits when the stop file ($CHURN_STOP, default
//! /tmp/opencode/ignition-churn-stop) appears or CHURN_SECS elapses
//! (default 600). Held memory is capped ($CHURN_MAX_MB, default 2048)
//! so a neighbor eval's allocations always fit.
//!
//! Run: cargo build -p tempura-bench-gpu --release --example vram_churn
//! then `nice -n 19 target/release/examples/vram_churn`.

use std::path::Path;
use std::time::{Duration, Instant};

use tempura_kernels::cutile_matmul::CutileMatMul;

fn main() {
    let secs: u64 = std::env::var("CHURN_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(600);
    let max_mb: usize = std::env::var("CHURN_MAX_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let stop = std::env::var("CHURN_STOP")
        .unwrap_or_else(|_| "/tmp/opencode/ignition-churn-stop".to_string());

    // Context bootstrap: CutileMatMul::new() binds the primary context
    // and owns the stream the eval's kernels would share.
    let mm = CutileMatMul::new().expect("vram_churn: context init");
    let stream = mm.stream();

    let start = Instant::now();
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng
    };
    let mut iter: u64 = 0;
    println!(
        "[churn] start: secs={secs} max_mb={max_mb} stop={stop} pid={}",
        std::process::id()
    );
    while start.elapsed() < Duration::from_secs(secs) {
        if (iter & 0xF) == 0 && Path::new(&stop).exists() {
            println!("[churn] stop file seen, exiting");
            break;
        }
        iter += 1;
        let r = next();
        let mb = 1 + ((r >> 33) as usize) % 64; // 1..=64 MiB per alloc
        let n_holds = 1 + ((r >> 50) as usize) % 8; // 1..=8 concurrent holds
        let raw = (r >> 20) & 1 == 1;
        let mut held: Vec<(cuda_core::sys::CUdeviceptr, usize)> = Vec::new();
        let mut held_mb = 0;
        for _ in 0..n_holds {
            if held_mb + mb > max_mb {
                break;
            }
            let bytes = mb * (1 << 20);
            let byte = 0x11 + ((next() >> 40) as u8) % 0xEE; // nonzero garbage
            let ptr = if raw {
                unsafe { cuda_core::memory::malloc_sync(bytes) }.ok()
            } else {
                unsafe { cuda_core::malloc_async(bytes, stream) }.ok()
            };
            let Some(ptr) = ptr else {
                break;
            };
            unsafe {
                cuda_core::memset_d8_async(ptr, byte, bytes, stream).expect("churn: dirty fill");
            }
            held_mb += mb;
            held.push((ptr, bytes));
        }
        if (r >> 13) & 1 == 1 {
            // occasional order perturbation: free in reverse
            held.reverse();
        }
        for (dptr, bytes) in held {
            let _ = bytes;
            let _ = if raw {
                unsafe { cuda_core::memory::free_sync(dptr) }
            } else {
                unsafe { cuda_core::free_async(dptr, stream) }
            };
        }
        if (r >> 7) & 1 == 1 {
            let _ = stream.synchronize();
        }
        let nap_ms = 5 + ((next() >> 35) as u64) % 40;
        std::thread::sleep(Duration::from_millis(nap_ms));
    }
    let _ = stream.synchronize();
    println!(
        "[churn] done after {} iters, {:.1}s",
        iter,
        start.elapsed().as_secs_f32()
    );
}
