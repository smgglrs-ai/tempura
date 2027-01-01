//! oxide-moe-route: Rust-level oxide rewrite of the hand-written sm_120 PTX
//! MoE router `kernels/src/moe_route_ptx.rs::moe_route_sm120` (mla-fast4).
//!
//! The cutile JIT cannot compile the routing shape (dynamic-index loads over
//! `&mut` tensors panic in `generics.rs` pointer instantiation -- bisected
//! over four restructures, 2026-12-02); the oxide full-Rust MIR path is the
//! remaining substrate. This kernel is the port: op-for-op the PTX's
//! sequence (same smem layout class, same shuffle butterflies, same
//! lane-0 sequential sums, same knock-out rounds), so the output is
//! IDENTICAL: expert ids exact, weights in the ex2.approx-vs-libm ulp
//! class (gated at 2e-6 by the tempura-side test).
//!
//! NOT Lean-verified: raw-pointer params (the `&mut [T]` form would
//! require a `disjoint_writes` proof, and the shared-memory knock-out
//! loop is the moe-twin boundary class -- see docs/status 2026-12-03b/04).
//! The kernel is gated by the SAME test as the PTX (ids exact vs the host
//! oracle) plus the DeepSeek-V2-Lite ppl gate.
//!
//! ABI: IDENTICAL to the PTX kernel (9 params: 4 raw pointers, 4 u32,
//! 1 f32, same order) and the SAME entry name -- the tempura host wrapper
//! picks which module bytes to load and the launch code is unchanged.
//!
//! Semantics (the EXACT host loop of forward_mla_moe):
//! - grid (n_used), block (32): ONE WARP per program; every program
//!   redundantly computes the full top-n_used selection and stores ONLY
//!   its own slot's (expert, weight)
//! - scores: sigmoid 1/(1+exp(-l)) with exp = ex2.approx x log2e, or
//!   softmax (warp max, per-expert exp(l-m) into shared, lane-0
//!   SEQUENTIAL ascending sum, per-expert /ssum)
//! - selection: iterative argmax over the biased key (score + bias[i])
//!   with strict `>` over ascending index; cross-lane ties resolve to
//!   the smallest global index
//! - knock-out: shared taken[] flag per expert (lane 0 writes, bar.sync
//!   publishes)
//! - weights: the UNBIASED scores in selection order; wsum accumulated
//!   sequentially; weights_norm w /= wsum when wsum > 0; then w *= scale

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{float, kernel, thread, warp, SharedArray};
use cuda_host::cuda_module;

/// Max experts (same as the PTX host: n_experts <= 2048).
const MAX_EXPERTS: usize = 2048;

/// log2(e) -- the PTX's 0x3FB8AA3B constant.
const LOG2E: f32 = 1.4426950408889634_f32;

/// -FLT_MAX bit pattern (the PTX's max-scan sentinel).
const NEG_FLT_MAX: f32 = f32::NEG_INFINITY;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub unsafe fn moe_route_sm120(
        sel_expert: *mut i32,
        sel_weight: *mut f32,
        logits: *const f32,
        bias: *const f32,
        n_experts: u32,
        n_used: u32,
        sigmoid: u32,
        weights_norm: u32,
        scale: f32,
    ) {
        // Shared memory: scores[E] f32 + taken[E] u32 (the PTX's 16 KiB
        // region, split into two typed arrays).
        static mut SCORES: SharedArray<f32, MAX_EXPERTS> = SharedArray::UNINIT;
        static mut TAKEN: SharedArray<u32, MAX_EXPERTS> = SharedArray::UNINIT;

        let lane = warp::lane_id(); // block is exactly one warp
        let slot = thread::blockIdx_x(); // this program's selection slot

        // ---- taken[] = 0 (strided over lanes) --------------------------
        let mut i = lane;
        while i < n_experts {
            TAKEN[i as usize] = 0;
            i += 32;
        }

        if sigmoid != 0 {
            // ---- sigmoid: 1/(1+exp(-l)) per expert ---------------------
            let mut i = lane;
            while i < n_experts {
                let l = *logits.add(i as usize);
                // (l*log2e)*(-1) == (-l)*log2e exactly (sign flip is exact)
                let e = float::ex2_approx_f32(-l * LOG2E);
                SCORES[i as usize] = 1.0_f32 / (1.0_f32 + e);
                i += 32;
            }
        } else {
            // ---- softmax: warp max over the strided logits -------------
            let mut m = NEG_FLT_MAX;
            let mut i = lane;
            while i < n_experts {
                let l = *logits.add(i as usize);
                if l > m {
                    m = l;
                }
                i += 32;
            }
            let mut d: u32 = 16;
            while d >= 1 {
                let t = f32::from_bits(warp::shuffle_xor(m.to_bits(), d));
                if t > m {
                    m = t;
                }
                d /= 2;
            }
            // exp(l - m) -> smem scores (strided); ex2.approx x log2e
            let mut i = lane;
            while i < n_experts {
                let l = *logits.add(i as usize);
                let e = float::ex2_approx_f32((l - m) * LOG2E);
                SCORES[i as usize] = e;
                i += 32;
            }
            thread::sync_threads();
            // lane 0: sequential ascending sum (host exps.iter().sum() order)
            let ssum_local = if lane == 0 {
                let mut s = 0.0_f32;
                let mut j = 0u32;
                while j < n_experts {
                    s = s + SCORES[j as usize];
                    j += 1;
                }
                s
            } else {
                0.0_f32
            };
            let ssum = f32::from_bits(warp::shuffle_sync(0xFFFF_FFFF, ssum_local.to_bits(), 0));
            // scores /= ssum (per element)
            let mut i = lane;
            while i < n_experts {
                let v = SCORES[i as usize];
                SCORES[i as usize] = v / ssum;
                i += 32;
            }
        }

        thread::sync_threads();

        // ---- selection rounds -------------------------------------------
        let mut wsum = 0.0_f32; // selection order (every lane, redundant)
        let mut my_e: u32 = 0;
        let mut my_w = 0.0_f32;
        let mut s = 0u32;
        while s < n_used {
            // per-lane best (untaken, biased key), ascending index / strict >
            let mut best_key = NEG_FLT_MAX;
            let mut best_idx: u32 = 0xFFFF_FFFF;
            let mut i = lane;
            while i < n_experts {
                let idx = i as usize;
                if TAKEN[idx] == 0 {
                    let key = SCORES[idx] + *bias.add(idx);
                    if key > best_key {
                        best_key = key;
                        best_idx = i;
                    }
                }
                i += 32;
            }
            // warp butterfly max of the lane best keys (keep own best_key
            // for the tie check below)
            let mut wmax = best_key;
            let mut d: u32 = 16;
            while d >= 1 {
                let t = f32::from_bits(warp::shuffle_xor(wmax.to_bits(), d));
                if t > wmax {
                    wmax = t;
                }
                d /= 2;
            }
            // smallest global index among the tied maxima (stable-sort rule)
            let mut cand: u32 = 0x7FFF_FFFF;
            if best_idx != 0xFFFF_FFFF && best_key == wmax {
                cand = best_idx;
            }
            let mut d: u32 = 16;
            while d >= 1 {
                let t = warp::shuffle_xor(cand, d);
                if t < cand {
                    cand = t;
                }
                d /= 2;
            }
            if cand != 0x7FFF_FFFF {
                // score of the winner (every lane reads smem)
                let wscore = SCORES[cand as usize];
                wsum = wsum + wscore;
                if s == slot {
                    my_e = cand;
                    my_w = wscore;
                }
                // knock out the winner (single writer: lane 0)
                if lane == 0 {
                    TAKEN[cand as usize] = 1;
                }
            }
            thread::sync_threads(); // publish the knock-out
            s += 1;
        }

        // ---- finish: norm + scale + store (lane 0) ----------------------
        if weights_norm != 0 && wsum > 0.0_f32 {
            my_w = my_w / wsum;
        }
        if scale != 1.0_f32 {
            my_w = my_w * scale;
        }
        if lane == 0 {
            *sel_expert.add(slot as usize) = my_e as i32;
            *sel_weight.add(slot as usize) = my_w;
        }
    }
}

/// The EXACT host routing semantics (the tempura-side oracle, copied from
/// kernels/src/moe_route_ptx.rs -- sigmoid/softmax scores, V3 selection
/// bias, stable descending sort + truncate, unbiased weights, weights_norm,
/// routed scale).
fn host_route(
    logits: &[f32],
    bias: &[f32],
    n_used: usize,
    sigmoid_gating: bool,
    weights_norm: bool,
    scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let scores: Vec<f32> = if sigmoid_gating {
        logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect()
    } else {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.iter().map(|e| e / sum).collect()
    };
    let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    for (i, s) in indexed.iter_mut().enumerate() {
        s.1 += bias[i];
    }
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.truncate(n_used);
    let mut weights: Vec<f32> = indexed.iter().map(|(i, _)| scores[*i]).collect();
    if weights_norm {
        let sum: f32 = weights.iter().sum();
        if sum > 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        }
    }
    if scale != 1.0 {
        for w in &mut weights {
            *w *= scale;
        }
    }
    (indexed.iter().map(|(i, _)| *i).collect(), weights)
}

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x as u32
    }
    fn f32_in(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next_u32() as f64 / u32::MAX as f64) as f32 * (hi - lo)
    }
}

fn run_case(
    module: &kernels::LoadedModule,
    stream: &cuda_core::Stream,
    e: usize,
    n_used: usize,
    sigmoid: bool,
    has_bias: bool,
    wnorm: bool,
    rng: &mut Rng,
) -> Result<(), Box<dyn std::error::Error>> {
    let scale = if wnorm { 2.5_f32 } else { 1.0 };
    let logits_h: Vec<f32> = (0..e).map(|_| rng.f32_in(-6.0, 6.0)).collect();
    let bias_h: Vec<f32> = if has_bias {
        (0..e).map(|_| rng.f32_in(-0.3, 0.3)).collect()
    } else {
        vec![0.0; e]
    };
    let d_logits = DeviceBuffer::from_host(stream, &logits_h)?;
    let d_bias = DeviceBuffer::from_host(stream, &bias_h)?;
    let mut sel_e_h = vec![0i32; n_used];
    let mut sel_w_h = vec![0f32; n_used];
    let d_sel_e = DeviceBuffer::from_host(stream, &sel_e_h)?;
    let d_sel_w = DeviceBuffer::from_host(stream, &sel_w_h)?;

    let cfg = LaunchConfig {
        grid_dim: (n_used as u32, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    // Run twice into the same buffers: identical results (determinism).
    for _ in 0..2 {
        unsafe {
            module.moe_route_sm120(
                stream,
                cfg,
                d_sel_e.cu_deviceptr() as *mut i32,
                d_sel_w.cu_deviceptr() as *mut f32,
                d_logits.cu_deviceptr() as *const f32,
                d_bias.cu_deviceptr() as *const f32,
                e as u32,
                n_used as u32,
                sigmoid as u32,
                wnorm as u32,
                scale,
            )
        }
        .expect("moe_route_sm120 launch");
    }
    sel_e_h = d_sel_e.to_host_vec(stream)?;
    sel_w_h = d_sel_w.to_host_vec(stream)?;

    let (want_e, want_w) = host_route(&logits_h, &bias_h, n_used, sigmoid, wnorm, scale);
    let got_e: Vec<usize> = sel_e_h.iter().map(|&v| v as usize).collect();
    if got_e != want_e {
        eprintln!(
            "FAIL ids (E={e} k={n_used} sig={sigmoid} bias={has_bias}): \
             got {got_e:?} want {want_e:?}"
        );
        std::process::exit(1);
    }
    for k in 0..n_used {
        if (sel_w_h[k] - want_w[k]).abs() > 2e-6 {
            eprintln!(
                "FAIL weight[{k}] {} vs {} (E={e} k={n_used} sig={sigmoid} \
                 bias={has_bias} wnorm={wnorm})",
                sel_w_h[k], want_w[k]
            );
            std::process::exit(1);
        }
    }
    println!(
        "PASS E={e} k={n_used} sig={sigmoid} bias={has_bias} wnorm={wnorm} \
         (ids exact, weights <= 2e-6, deterministic x2)"
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== oxide-moe-route: Rust oxide MoE router (moe_route_sm120) ===\n");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { kernels::load(&ctx) }?;

    // The tempura-side test matrix (moe_route_ptx.rs): E x n_used x gating
    // x bias x norm. Random wide-range logits keep score gaps far above
    // the ex2.approx ulp class, so ids are exact.
    let mut rng = Rng(0x524F_5554);
    for &e in &[8usize, 33, 64, 100] {
        for &n_used in &[1usize, 6] {
            for &sigmoid in &[true, false] {
                for &has_bias in &[false, true] {
                    for &wnorm in &[false, true] {
                        run_case(
                            &module, &stream, e, n_used, sigmoid, has_bias, wnorm, &mut rng,
                        )?;
                    }
                }
            }
        }
    }
    println!("\nall cases PASS");
    Ok(())
}
