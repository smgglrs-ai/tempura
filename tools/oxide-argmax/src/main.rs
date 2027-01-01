//! oxide-argmax: Lean-verified GPU greedy argmax over f32 logits.
//!
//! Rust-level oxide rewrite of the hand-written PTX kernel
//! `kernels/src/greedy_argmax.rs::greedy_argmax_u64` (the decode-path greedy
//! fast path), per the docs/status 2026-12-02d §4(a) scoping: the control
//! flow is exactly #1891's argmax_rows shape (block-strided multi-read loop +
//! CTA-uniform guards) with #1892's verified global atomic for the cross-CTA
//! combine.
//!
//! Semantics (must match the PTX kernel EXACTLY -- argmax is exact):
//!   key(b)   = b | 0x80000000  if sign bit clear, else !b   (float order key)
//!   packed   = (key as u64) << 32 | idx
//!   result   = max over all packed values (plain integer max)
//! On exact float ties the HIGHER index wins (matches Rust's
//! `max_by(partial_cmp)`); NaN maps to a large key and wins (logits are
//! gated NaN-free upstream; documented divergence: bit-exact -0.0/+0.0).
//! Integer max is associative/commutative/idempotent, so the reduction tree
//! shape is free: the output is bit-identical to the PTX kernel's regardless
//! of the (different) cross-warp reduce below.
//!
//! Grid: (ceil(n / 2048), 1, 1); block (256, 1, 1); each thread scans 8
//! elements block-strided. ABI: out {ptr, len} (DeviceAtomicU64), logits
//! {ptr, len}, n u32 -- 5 params (the PTX kernel had 3 raw pointers; the
//! tempura host wrapper branches on which module it loaded).
//!
//! The output slot is pre-zeroed by the caller per step; any real non-NaN
//! float packs to a nonzero key so a zeroed buffer cannot win.

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU64};
use cuda_device::{kernel, launch_bounds, launch_contract, thread, verify, warp, SharedArray};
use cuda_host::cuda_module;

/// Threads per block (256 threads = 8 warps of 32 lanes).
const BLOCK_SIZE: u32 = 256;
/// Elements per thread (block-strided scan).
const ELEMS_PER_THREAD: u64 = 8;
/// Warps per 256-thread block.
const WARPS_PER_BLOCK: usize = (BLOCK_SIZE as usize) / 32;

#[cuda_module]
mod kernels {
    use super::*;

    /// Lean-verified greedy argmax (see module docs for the semantics).
    ///
    /// Lean 4 verification (#1891 argmax_rows shape + #1892 atomics):
    /// - `no_oob_idx(logits, out, PARTS)`: logits reads at
    ///   `blk*2048 + tid + i*256` guarded by `< n <= logits.len()` (u64 math,
    ///   recipe rule 3); PARTS accesses are `tid/32 < 8` (group-leader slot)
    ///   and the linear scan `w < 8`; out is `[0]` guarded by
    ///   `out.len() >= 1`.
    /// - `no_data_race(out, PARTS)`: out[0] is only touched through the
    ///   `DeviceAtomicU64` (morally strong at .gpu scope); each PARTS slot is
    ///   written by exactly one thread (`lane == 0` of warp `tid/32`).
    /// - `uniform_barriers`: the single `sync_threads` separates the PARTS
    ///   writes from the reads.
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (logits.len() >= n, out.len() >= 1),
    )]
    #[verify(
        no_oob_idx(logits, out, PARTS),
        no_data_race(out, PARTS),
        uniform_barriers
    )]
    #[kernel]
    pub fn greedy_argmax_u64(out: &mut [DeviceAtomicU64], logits: &[f32], n: u32) {
        /// Per-warp packed-u64 partials for the cross-warp reduce.
        static mut PARTS: SharedArray<u64, WARPS_PER_BLOCK> = SharedArray::UNINIT;

        let blk = thread::blockIdx_x();
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();

        // Local packed max over this thread's 8 block-strided elements.
        // Index math in u64 (recipe rule 3): u32 arithmetic verifies mod
        // 2^32 and the no_oob VC fails under wraparound.
        let base = (blk as u64) * (BLOCK_SIZE as u64 * ELEMS_PER_THREAD) + tid as u64;
        let mut best: u64 = 0; // 0 = empty (no real float packs to 0)
        let mut i: u64 = 0;
        while i < ELEMS_PER_THREAD {
            let idx = base + i * (BLOCK_SIZE as u64);
            if idx < n as u64 {
                let b = logits[idx as usize].to_bits();
                // float -> ordered u32 key: sign clear -> b | 0x80000000, else ~b
                let key = if b & 0x8000_0000 == 0 {
                    b | 0x8000_0000
                } else {
                    b ^ 0xFFFF_FFFF
                };
                let packed = (key as u64) << 32 | idx;
                if packed > best {
                    best = packed;
                }
            }
            i += 1;
        }

        // Intra-warp butterfly max over u64 (two u32 shuffles -- the
        // whitelisted u32 wrappers; recipe rule 2: avoid unproven helpers).
        let mut delta: u32 = 16;
        while delta >= 1 {
            let t_hi = warp::shuffle_xor((best >> 32) as u32, delta);
            let t_lo = warp::shuffle_xor(best as u32, delta);
            let t = ((t_hi as u64) << 32) | (t_lo as u64);
            if t > best {
                best = t;
            }
            delta /= 2;
        }

        // Cross-warp stage (recipe rule 4): PARTS[tid/32] written by the
        // lane==0 thread of warp tid/32 -- exact division of tid, injective
        // on the guarded writer domain.
        if lane == 0 {
            PARTS[tid / 32] = best;
        }
        thread::sync_threads();

        // Every thread folds the 8 partials (linear scan, fixed order).
        let mut total = PARTS[0];
        let mut w = 1usize;
        while w < WARPS_PER_BLOCK {
            let v = PARTS[w];
            if v > total {
                total = v;
            }
            w += 1;
        }

        // One .gpu-scoped atomic max per CTA into the pre-zeroed output.
        if tid == 0 {
            out[0].fetch_max(total, AtomicOrdering::Relaxed);
        }
    }
}

/// CPU oracle: the packed-integer-max semantics (exact, order-free).
fn oracle_packed_argmax(logits: &[f32]) -> u64 {
    let mut best: u64 = 0;
    for (idx, &f) in logits.iter().enumerate() {
        let b = f.to_bits();
        let key = if b & 0x8000_0000 == 0 {
            b | 0x8000_0000
        } else {
            b ^ 0xFFFF_FFFF
        };
        let packed = ((key as u64) << 32) | (idx as u64);
        if packed > best {
            best = packed;
        }
    }
    best
}

fn run_case(
    module: &kernels::LoadedModule,
    stream: &cuda_core::Stream,
    logits_host: &[f32],
    label: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let n = logits_host.len();
    let d_logits = DeviceBuffer::from_host(stream, logits_host)?;
    let grid = n
        .div_ceil((BLOCK_SIZE * ELEMS_PER_THREAD as u32) as usize)
        .max(1) as u32;
    let cfg = LaunchConfig1D::new(grid, BLOCK_SIZE, 0);

    // Run twice into a freshly-zeroed slot: the result must be identical
    // across launches (determinism).
    let mut got = [0u64; 2];
    let prep = module.prepare_greedy_argmax_u64(cfg)?;
    for round in 0..2 {
        let mut d_out = DeviceBuffer::from_host(stream, &[0u64])?.wrap_elem::<DeviceAtomicU64>();
        module.greedy_argmax_u64(stream, &prep, &mut d_out, &d_logits, n as u32)?;
        got[round] = d_out.peel_elem::<u64>().to_host_vec(stream)?[0];
    }

    let expected = oracle_packed_argmax(logits_host);
    if got[0] != expected || got[1] != expected {
        eprintln!(
            "FAIL {label}: n={n} got={:016x}/{:016x} expected={:016x}",
            got[0], got[1], expected
        );
        std::process::exit(1);
    }
    println!(
        "PASS {label}: n={n} argmax_idx={} (deterministic x2)",
        (expected & 0xFFFF_FFFF)
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== oxide-argmax: Lean-verified greedy argmax ===\n");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { kernels::load(&ctx) }?;

    // Deterministic pseudo-random logits (no NaN; includes negatives and
    // values on both sides of zero so the ordered-key mapping is exercised).
    let mut rng: u64 = 0x243F_6A88_85A3_08D3;
    let mut next_f32 = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // 24 random mantissa bits around 1.0, random sign.
        let bits = (0x3F80_0000u32 | (rng >> 40) as u32) | ((rng >> 63) as u32) * 0x8000_0000;
        f32::from_bits(bits)
    };

    // Shape sweep: sub-block, exact block multiples, ragged tails, the real
    // vocab width (128256).
    let shapes: Vec<usize> = vec![1, 100, 2047, 2048, 2049, 5000, 65536, 128256];
    for &n in &shapes {
        let logits: Vec<f32> = (0..n).map(|_| next_f32()).collect();
        run_case(&module, stream.as_ref(), &logits, &format!("random-n{n}"))?;
    }

    // All-ties: every value equal -> the HIGHEST index must win (the packed
    // max tie-break; matches Rust max_by semantics).
    let ties: Vec<f32> = vec![0.5f32; 10000];
    run_case(&module, stream.as_ref(), &ties, "ties-high-idx")?;

    // All-negative: the ordered-key mapping must order negatives correctly.
    let negs: Vec<f32> = (0..9000).map(|i| -((i % 977) as f32) - 0.25).collect();
    run_case(&module, stream.as_ref(), &negs, "all-negative")?;

    // Single maximum at a known position in a multi-CTA grid.
    let mut needle: Vec<f32> = vec![-1.0f32; 5000];
    needle[3123] = 42.0;
    run_case(&module, stream.as_ref(), &needle, "needle-3123")?;

    println!("\nAll oxide-argmax cases passed (oracle-exact, deterministic).");
    Ok(())
}
