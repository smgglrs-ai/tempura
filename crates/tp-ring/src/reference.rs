//! The order-faithful reference — the numerical SPEC of the ring.
//!
//! Simulates the distributed collective step by step with the same chunk
//! boundaries and the same per-element add sequence. Sends are snapshotted
//! at the start of each step and adds applied after — equivalent to the
//! distributed run because the driver's per-segment gating guarantees each
//! rank folds exactly the arrival of step `t-1` into the chunk it sends at
//! step `t`, and adds at different ranks within a step touch different
//! chunks (so intra-step rank order cannot matter).

use crate::schedule::{chunk_range, phase_at, send_chunk, total_steps};

/// `inputs[r]` is rank `r`'s buffer. Returns the expected post-allreduce
/// buffer of each rank. Panics on ragged input.
pub fn ring_reference(inputs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let n = inputs.len();
    assert!(n >= 1);
    if n == 1 {
        return inputs.to_vec();
    }
    let m = inputs[0].len();
    assert!(inputs.iter().all(|v| v.len() == m), "ragged inputs");
    let mut buf: Vec<Vec<f32>> = inputs.to_vec();
    for step in 0..total_steps(n as u32) {
        // Snapshot every rank's send chunk BEFORE any add of this step.
        let sends: Vec<(usize, usize, Vec<f32>)> = (0..n)
            .map(|r| {
                let c = send_chunk(r as u32, step, n as u32) as usize;
                let (lo, hi) = chunk_range(m, c as u32, n as u32);
                (lo, hi, buf[r][lo..hi].to_vec())
            })
            .collect();
        for r in 0..n {
            let p = (r + n - 1) % n;
            let recv_chunk = send_chunk(p as u32, step, n as u32) as usize;
            let (lo, hi) = chunk_range(m, recv_chunk as u32, n as u32);
            let incoming = &sends[p];
            assert_eq!(
                (incoming.0, incoming.1),
                (lo, hi),
                "send/recv chunk misalignment"
            );
            match phase_at(step, n as u32) {
                crate::schedule::Phase::ReduceScatter => {
                    for k in lo..hi {
                        buf[r][k] += incoming.2[k - lo];
                    }
                }
                crate::schedule::Phase::AllGather => {
                    buf[r][lo..hi].copy_from_slice(&incoming.2);
                }
            }
        }
    }
    buf
}

/// Naive left-to-right full-buffer summation — what a non-order-faithful
/// implementation would produce. Kept for the honesty gate: the ring does
/// NOT match this bit-exactly (chunk `c`'s rotation starts at rank `c`).
pub fn naive_sum(inputs: &[Vec<f32>]) -> Vec<f32> {
    let m = inputs[0].len();
    let mut out = vec![0f32; m];
    for v in inputs {
        for k in 0..m {
            out[k] += v[k];
        }
    }
    out
}
