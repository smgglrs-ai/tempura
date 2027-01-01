//! #50 rung 5 — the nemochonk sparse-MQA DECODE attention on GPU (the
//! flash-decoding class, the `qsa_gather_attn_split` pattern verbatim
//! minus the cell indirection): the dense-window online-softmax
//! attention over the per-session device K/V mirror, split over the
//! kv window with a fixed-order combine.
//!
//! WHY DENSE, and the CONTRACT (the engaged-mask round, #50): the model's
//! own reference attends ONLY the indexer's top-k rows once the cache
//! exceeds top_k (2048) — the INTERSECTION. This kernel is the
//! DENSE-WINDOW class and runs ONLY while n_kv <= top_k, where the
//! mask-free row is exact (every cell visible, the top-k is the whole
//! set — llama.cpp skips its indexer graph there too). The engine gates
//! the consult on !engage; engaged decode rows run the CPU masked
//! reference (bit-identical to the CPU arm). The kernel's gather
//! extension (top-k cell indirection, the qsa pattern) is the recorded
//! follow-up alongside the indexer scores/top-k GPU port.
//!
//! Numerics class: the CPU arm computes per head a max-subtract softmax
//! (`vec_soft_max_f32_inplace`, f64 sum) and a cell-order kqv
//! accumulation; the GPU runs online softmax in the log2 domain
//! (exp2) with split-local accumulation and an ascending-order
//! combine — a reassociation + exp-vs-exp2 class, NOT bit-identical.
//! The gate is the cancellation-aware band (|diff| <= tol * abs_acc,
//! CPU-anchored, `test_nemo_attn_band_vs_naive_masked`) + the ppl arms.

use std::sync::Arc;

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, IntoPartition, TileKernel};
use cutile::tensor::{Reshape, Tensor};

use crate::{KernelError, Result};

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// Dense-window decode attention, SPLIT over the kv window
    /// (flash-decoding): grid n_heads*splits, program (h, s) covers
    /// cells [s*chunk, (s+1)*chunk) with chunk = ceil(n_kv/splits);
    /// writes partial (acc, m, l) into `pacc` [n_heads*splits*HD] and
    /// the per-program scalars `pm`/`pl` [n_heads*splits] (empty ranges
    /// store m=-inf, l=0, acc=0 -- the combine treats them as no-ops).
    /// Online softmax per split in the log2 domain (the qsa idiom:
    /// score carries scale/log2(e), exp2 recovers the exp domain).
    /// `k`/`v` are FLAT [cap*HD] mirrors; only rows [0, n_kv) are read.
    #[cutile::entry()]
    pub fn nemo_mqa_attn_split<const HD: i32>(
        pacc: &mut Tensor<f32, { [HD] }>,
        pm: &mut Tensor<f32, { [1] }>,
        pl: &mut Tensor<f32, { [1] }>,
        q: &Tensor<f32, { [-1] }>,
        k: &Tensor<f32, { [-1] }>,
        v: &Tensor<f32, { [-1] }>,
        n_kv: i32,
        splits: i32,
        scale: f32,
    ) {
        let pid = program_id(0);
        let h = pid / splits;
        let s = pid % splits;
        let chunk = (n_kv + splits - 1) / splits;
        let c0 = s * chunk;
        let c1 = if c0 + chunk < n_kv { c0 + chunk } else { n_kv };
        let q_tile: Tile<f32, { [HD] }> = q.partition(shape![HD]).load([h]);
        let part_k = k.partition(shape![HD]);
        let part_v = v.partition(shape![HD]);
        let mut m: Tile<f32, { [1] }> = constant(f32::NEG_INFINITY, shape![1]);
        let mut l: Tile<f32, { [1] }> = constant(0.0_f32, shape![1]);
        let mut acc: Tile<f32, { [HD] }> = constant(0.0_f32, shape![HD]);
        let two: Tile<f32, { [] }> = constant(2.0_f32, shape![]);
        let log2_val: f32 = tile_to_scalar(log(two));
        let scale_log2: Tile<f32, { [1] }> = broadcast_scalar(scale / log2_val, shape![1]);
        let mut c: i32 = c0;
        while c < c1 {
            let k_tile: Tile<f32, { [HD] }> = part_k.load([c]);
            let qk_sum: Tile<f32, { [] }> = reduce_sum(q_tile * k_tile, 0i32);
            let score: Tile<f32, { [1] }> = qk_sum.reshape(shape![1]) * scale_log2;
            let m_new: Tile<f32, { [1] }> = max_tile(m, score);
            let alpha: Tile<f32, { [1] }> = exp2(m - m_new, ftz::Disabled);
            let p: Tile<f32, { [1] }> = exp2(score - m_new, ftz::Disabled);
            let v_tile: Tile<f32, { [HD] }> = part_v.load([c]);
            l = l * alpha + p;
            acc = acc * alpha.broadcast(shape![HD]) + v_tile * p.broadcast(shape![HD]);
            m = m_new;
            c = c + 1;
        }
        pacc.store(acc);
        pm.store(m);
        pl.store(l);
    }

    /// Combine the split partials in ASCENDING split order (fixed,
    /// deterministic): out = (sum_s acc_s * exp2(m_s - m_g)) /
    /// (sum_s l_s * exp2(m_s - m_g)). Grid: n_heads.
    #[cutile::entry()]
    pub fn nemo_mqa_attn_combine<const HD: i32>(
        out: &mut Tensor<f32, { [HD] }>,
        pacc: &Tensor<f32, { [-1] }>,
        pm: &Tensor<f32, { [-1] }>,
        pl: &Tensor<f32, { [-1] }>,
        splits: i32,
    ) {
        let h = program_id(0);
        let m_part = pm.partition(shape![1]);
        let l_part = pl.partition(shape![1]);
        let acc_part = pacc.partition(shape![HD]);
        // global max over the splits (ascending order)
        let mut m_g: Tile<f32, { [1] }> = constant(f32::NEG_INFINITY, shape![1]);
        let mut s: i32 = 0;
        while s < splits {
            let m_s: Tile<f32, { [1] }> = m_part.load([h * splits + s]);
            m_g = max_tile(m_g, m_s);
            s = s + 1;
        }
        let mut l_g: Tile<f32, { [1] }> = constant(0.0_f32, shape![1]);
        let mut acc: Tile<f32, { [HD] }> = constant(0.0_f32, shape![HD]);
        s = 0;
        while s < splits {
            let m_s: Tile<f32, { [1] }> = m_part.load([h * splits + s]);
            let l_s: Tile<f32, { [1] }> = l_part.load([h * splits + s]);
            let w: Tile<f32, { [1] }> = exp2(m_s - m_g, ftz::Disabled);
            l_g = l_g + l_s * w;
            let a_s: Tile<f32, { [HD] }> = acc_part.load([h * splits + s]);
            acc = acc + a_s * w.broadcast(shape![HD]);
            s = s + 1;
        }
        out.store(true_div(acc, l_g.broadcast(shape![HD])));
    }
}

fn err(e: impl std::fmt::Display) -> KernelError {
    KernelError::InvalidConfig(e.to_string())
}

/// Host wrapper for the nemochonk decode-attention kernel pair: owns
/// the FIXED-SIZE partial buffers (step-invariant sizes — the qsa
/// take_buf lesson: an n_kv-derived split count would grow a new
/// buffer size every step) and launches split + combine on the
/// caller's stream. The k/v mirror tensors are passed in per call
/// (engine-owned, per-session); only rows [0, n_kv) are read.
pub struct NemoAttn {
    n_heads: usize,
    hd: usize,
    splits: usize,
    pacc: Tensor<f32>,
    pm: Tensor<f32>,
    pl: Tensor<f32>,
}

impl NemoAttn {
    pub fn new(stream: &Arc<Stream>, n_heads: usize, hd: usize, splits: usize) -> Result<Self> {
        let pacc = api::zeros::<f32>(&[n_heads * splits * hd])
            .sync_on(stream)
            .map_err(err)?;
        let pm = api::zeros::<f32>(&[n_heads * splits])
            .sync_on(stream)
            .map_err(err)?;
        let pl = api::zeros::<f32>(&[n_heads * splits])
            .sync_on(stream)
            .map_err(err)?;
        Ok(Self {
            n_heads,
            hd,
            splits,
            pacc,
            pm,
            pl,
        })
    }

    /// Run the split + combine pair over `q` [n_heads*hd] and the
    /// mirrors `k`/`v` (rows [0, n_kv) of the flat [cap*hd] buffers),
    /// writing the [n_heads*hd] attention output INTO `out` (an
    /// engine-owned persistent cell; async — no trailing sync).
    pub fn attn_into_async(
        &self,
        out: &Arc<Tensor<f32>>,
        q: &Arc<Tensor<f32>>,
        k: &Arc<Tensor<f32>>,
        v: &Arc<Tensor<f32>>,
        n_kv: usize,
        scale: f32,
        stream: &Arc<Stream>,
    ) -> Result<()> {
        let n = self.n_heads * self.hd;
        if q.size() < n || k.size() < n_kv * self.hd || v.size() < n_kv * self.hd || out.size() < n
        {
            return Err(KernelError::DimensionMismatch {
                expected: n,
                got: q.size(),
            });
        }
        if n_kv == 0 {
            return Err(KernelError::InvalidConfig("nemo attn: n_kv == 0".into()));
        }
        // borrowed views over the persistent partials (the engine's
        // relu_clamp_sq pattern: mut-arg entries take partitioned
        // borrowed views; the buffers stay owned here)
        let mk_view = |t: &Tensor<f32>, elems: usize| -> Tensor<f32> {
            unsafe {
                Tensor::borrow_raw_parts(
                    t.device_pointer().cu_deviceptr(),
                    t.context().clone(),
                    vec![elems as i32],
                    vec![1],
                )
            }
        };
        let np = self.n_heads * self.splits;
        let pacc_v = mk_view(&self.pacc, np * self.hd);
        let pm_v = mk_view(&self.pm, np);
        let pl_v = mk_view(&self.pl, np);
        let (pacc_p, pm_p, pl_p, _, _, _, _, _, _) = unsafe {
            kernels::nemo_mqa_attn_split(
                pacc_v.partition([self.hd]),
                pm_v.partition([1]),
                pl_v.partition([1]),
                q.clone(),
                k.clone(),
                v.clone(),
                n_kv as i32,
                self.splits as i32,
                scale,
            )
            .generics(vec![self.hd.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        let pacc_t = Arc::new(pacc_p.unpartition());
        let pm_t = Arc::new(pm_p.unpartition());
        let pl_t = Arc::new(pl_p.unpartition());
        let out_view: Tensor<f32> = mk_view(out, n);
        let (_o, _, _, _, _) = unsafe {
            kernels::nemo_mqa_attn_combine(
                out_view.partition([self.hd]),
                pacc_t.clone(),
                pm_t.clone(),
                pl_t.clone(),
                self.splits as i32,
            )
            .generics(vec![self.hd.to_string()])
            .async_on(stream)
            .map_err(err)?
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The band gate: the GPU split+combine pair vs the production CPU
    /// reference `naive_attention_masked` (the oracle IS the CPU kernel
    /// the engine's fallback runs — no reimplementation), cancellation-
    /// aware: |diff| <= TOL * abs_acc per element, abs_acc = the
    /// sum of |p_cell * v_cell| the CPU accumulation actually adds.
    /// The online-softmax/exp2 reassociation class, measured + pinned.
    #[test]
    #[cfg(feature = "cutile")]
    fn test_nemo_attn_band_vs_naive_masked() {
        let device = Arc::new(cuda_core::Device::new(0).expect("cuda device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        let n_heads = 16usize;
        let hd = 256usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut max_rel: f32 = 0.0;
        // two window classes: the short gate window and the 512-cell
        // ppl window (the split-count coverage: chunk boundaries at
        // splits=8)
        for &n_kv in &[64usize, 512usize] {
            // deterministic synthetic pool (seeded LCG — real-activation
            // scale: q/k ~ N(0,1)-ish dots, v ~ [-1,1])
            let mut state = 0x853c49e6748fea9bu64 ^ (n_kv as u64);
            let mut rnd = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as i32) as f32 / (i32::MAX as f32) * 2.0 - 1.0
            };
            let q: Vec<f32> = (0..n_heads * hd).map(|_| rnd() * 2.0).collect();
            let k: Vec<f32> = (0..n_kv * hd).map(|_| rnd() * 1.5).collect();
            let v: Vec<f32> = (0..n_kv * hd).map(|_| rnd()).collect();

            // the CPU arm: the engine's exact decode call (mask = the
            // all-visible causal row at pos = n_kv-1)
            let mask = vec![0.0f32; n_kv];
            let mut cpu = vec![0.0f32; n_heads * hd];
            crate::attention::naive_attention_masked(
                &q,
                &k,
                &v,
                &mut cpu,
                1,
                1,
                n_kv,
                n_heads,
                1,
                hd,
                scale,
                Some(&mask),
                None,
                None,
            )
            .unwrap();

            // the CPU arm's abs_acc per element (the softmax weights
            // recomputed exactly as the reference does)
            let mut abs_acc = vec![0.0f32; n_heads * hd];
            for h in 0..n_heads {
                let q_vec = &q[h * hd..(h + 1) * hd];
                let mut scores = vec![0.0f32; n_kv];
                for c in 0..n_kv {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_vec[d] * k[c * hd + d];
                    }
                    scores[c] = dot * scale;
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let _sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores, max);
                let inv = (1.0 / _sum) as f32;
                for s in scores.iter_mut() {
                    *s *= inv;
                }
                for d in 0..hd {
                    let mut a = 0.0f32;
                    for c in 0..n_kv {
                        a += (scores[c] * v[c * hd + d]).abs();
                    }
                    abs_acc[h * hd + d] = a;
                }
            }

            // the GPU arm
            let attn = NemoAttn::new(&stream, n_heads, hd, 8).unwrap();
            let q_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(q.clone()))
                .sync_on(&stream)
                .unwrap()
                .into();
            let k_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(k.clone()))
                .sync_on(&stream)
                .unwrap()
                .into();
            let v_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(v.clone()))
                .sync_on(&stream)
                .unwrap()
                .into();
            let out_dev: Arc<Tensor<f32>> = api::zeros::<f32>(&[n_heads * hd])
                .sync_on(&stream)
                .unwrap()
                .into();
            attn.attn_into_async(&out_dev, &q_dev, &k_dev, &v_dev, n_kv, scale, &stream)
                .unwrap();
            use cutile::prelude::ToHostVec;
            let gpu: Vec<f32> = out_dev
                .to_host_vec()
                .sync_on(&stream)
                .map_err(|e| e.to_string())
                .unwrap();

            // the band: measured class ~1e-5 rel of abs_acc; the gate
            // holds 10x margin (the rung-2 cancellation-aware form —
            // a naive rel-to-result denominator false-positives on
            // cancellation-heavy sums)
            const TOL: f32 = 1e-4;
            for i in 0..n_heads * hd {
                let diff = (gpu[i] - cpu[i]).abs();
                assert!(
                    diff <= TOL * abs_acc[i] + 1e-7,
                    "n_kv {n_kv} elem {i}: |{:e} - {:e}| = {diff:e} > {TOL:e} * {:e}",
                    gpu[i],
                    cpu[i],
                    abs_acc[i]
                );
                if abs_acc[i] > 1e-6 {
                    max_rel = max_rel.max(diff / abs_acc[i]);
                }
            }
            eprintln!(
                "NEMO-ATTN-BAND n_kv {n_kv}: worst rel-of-abs_acc {max_rel:.3e} (gate {TOL:.0e})"
            );
        }
    }
}
