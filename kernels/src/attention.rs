pub use crate::Attention;
use crate::Result;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
use cuda_core::DeviceBuffer;

// -- Dot product strategies -------------------------------------------------

#[cfg(feature = "cpu")]
#[inline(always)]
fn dot_f32(q: &[f32], k: &[f32]) -> f32 {
    q.iter().zip(k).map(|(a, b)| a * b).sum()
}

#[cfg(feature = "cpu")]
#[inline(always)]
fn dot_f16(q: &[f32], k: &[f32]) -> f32 {
    q.iter()
        .zip(k)
        .map(|(a, b)| half::f16::from_f32(*a).to_f32() * half::f16::from_f32(*b).to_f32())
        .sum()
}

// -- Naive attention (parameterized by dot product) -------------------------

#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
fn naive_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window: Option<usize>,
    dot_fn: fn(&[f32], &[f32]) -> f32,
) -> Result<()> {
    let heads_per_group = num_heads / num_kv_heads;

    for b in 0..batch {
        for h in 0..num_heads {
            let kv_h = h / heads_per_group;
            for s in 0..seq_len {
                let q_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                let q_vec = &q[q_offset..q_offset + head_dim];

                let cache_offset = kv_len - seq_len;
                let causal_limit = cache_offset + s;
                let window_start = match window {
                    Some(w) if causal_limit >= w => causal_limit - w + 1,
                    _ => 0,
                };

                let mut scores = vec![0.0f32; kv_len];
                for (kv_s, score) in scores.iter_mut().enumerate() {
                    if kv_s > causal_limit || kv_s < window_start {
                        *score = f32::NEG_INFINITY;
                        continue;
                    }
                    let k_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
                    let k_vec = &k[k_offset..k_offset + head_dim];
                    *score = dot_fn(q_vec, k_vec) * scale;
                }

                let scores_in = scores.clone();
                crate::ggml::ops_llama::soft_max_rows_f32(
                    &scores_in,
                    &mut scores,
                    None,
                    kv_len,
                    1.0,
                );

                let o_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                for d in 0..head_dim {
                    let mut val = 0.0f32;
                    for (kv_s, &score) in scores.iter().enumerate() {
                        let v_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim + d;
                        val += score * v[v_offset];
                    }
                    output[o_offset + d] = val;
                }
            }
        }
    }

    Ok(())
}

/// Optimized multi-token attention: parallel over heads, pre-allocated scores,
/// SIMD dot products. Matches ggml semantics (f64 softmax sum, ggml_exp).
fn optimized_attention_ggml(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    _batch: usize,
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window: Option<usize>,
) -> Result<()> {
    let heads_per_group = num_heads / num_kv_heads;
    let out_ptr = output.as_mut_ptr() as usize;
    let q_ptr = q.as_ptr() as usize;
    let k_ptr = k.as_ptr() as usize;
    let v_ptr = v.as_ptr() as usize;

    crate::thread_pool::global_pool().parallel_chunks(num_heads * seq_len, 1, &|start, end| {
        let q_sl = unsafe { std::slice::from_raw_parts(q_ptr as *const f32, q.len()) };
        let k_sl = unsafe { std::slice::from_raw_parts(k_ptr as *const f32, k.len()) };
        let v_sl = unsafe { std::slice::from_raw_parts(v_ptr as *const f32, v.len()) };

        let mut scores = vec![0.0f32; kv_len];

        for idx in start..end {
            let h = idx / seq_len;
            let s = idx % seq_len;
            let kv_h = h / heads_per_group;

            let q_offset = (s * num_heads + h) * head_dim;
            let q_vec = &q_sl[q_offset..q_offset + head_dim];

            let cache_offset = kv_len - seq_len;
            let causal_limit = cache_offset + s;
            let window_start = match window {
                Some(w) if causal_limit >= w => causal_limit - w + 1,
                _ => 0,
            };

            for (kv_s, score) in scores.iter_mut().enumerate() {
                if kv_s > causal_limit || kv_s < window_start {
                    *score = f32::NEG_INFINITY;
                    continue;
                }
                let k_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
                *score = dot_f32(q_vec, &k_sl[k_offset..k_offset + head_dim]) * scale;
            }

            let mut max_score = f32::NEG_INFINITY;
            for &sc in &scores[..kv_len] {
                if sc > max_score {
                    max_score = sc;
                }
            }

            let sum =
                crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores[..kv_len], max_score);
            let inv_sum = (1.0 / sum) as f32;
            for sc in &mut scores[..kv_len] {
                *sc *= inv_sum;
            }

            let o_offset = (s * num_heads + h) * head_dim;
            let out_sl = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(o_offset), head_dim)
            };
            for d in 0..head_dim {
                let mut val = 0.0f32;
                for (kv_s, &score) in scores[..kv_len].iter().enumerate() {
                    let v_offset = (kv_s * num_kv_heads + kv_h) * head_dim + d;
                    val += score * v_sl[v_offset];
                }
                out_sl[d] = val;
            }
        }
    });

    Ok(())
}

/// GGML-compatible naive attention: f64 softmax sum, standard expf.
/// Translated from ggml.c:14576 (softmax) + ggml.c:16660 (mul_mat for QKV).
#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
fn naive_attention_ggml(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window: Option<usize>,
) -> Result<()> {
    let heads_per_group = num_heads / num_kv_heads;

    for b in 0..batch {
        for h in 0..num_heads {
            let kv_h = h / heads_per_group;
            for s in 0..seq_len {
                let q_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                let q_vec = &q[q_offset..q_offset + head_dim];

                let cache_offset = kv_len - seq_len;
                let causal_limit = cache_offset + s;
                let window_start = match window {
                    Some(w) if causal_limit >= w => causal_limit - w + 1,
                    _ => 0,
                };

                // C: QK dot product with scale
                let mut scores = vec![0.0f32; kv_len];
                for (kv_s, score) in scores.iter_mut().enumerate() {
                    if kv_s > causal_limit || kv_s < window_start {
                        *score = f32::NEG_INFINITY;
                        continue;
                    }
                    let k_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
                    let k_vec = &k[k_offset..k_offset + head_dim];
                    // C: ggml_vec_dot_f32 then scale
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    *score = dot * scale;
                }

                // C: ggml_vec_max_f32
                let mut max_score = f32::NEG_INFINITY;
                for &s in &scores {
                    if s > max_score {
                        max_score = s;
                    }
                }

                // C: ggml_vec_soft_max_f32 -- AVX2 polynomial exp path
                let sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores, max_score);

                // C: sum = 1.0/sum; ggml_vec_scale_f32(nc, dp, sum);
                let inv_sum = (1.0 / sum) as f32;
                for s in &mut scores {
                    *s *= inv_sum;
                }

                // C: V weighted sum
                let o_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                for d in 0..head_dim {
                    let mut val = 0.0f32;
                    for (kv_s, &score) in scores.iter().enumerate() {
                        let v_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim + d;
                        val += score * v[v_offset];
                    }
                    output[o_offset + d] = val;
                }
            }
        }
    }

    Ok(())
}

/// GGML-compatible attention with logit softcapping.
/// After computing score = dot(q, k) * scale, applies tanh(score/cap) * cap
/// before softmax. Used by Gemma 2 and similar architectures.
#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
fn naive_attention_ggml_softcap(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window: Option<usize>,
    cap: f32,
) -> Result<()> {
    let heads_per_group = num_heads / num_kv_heads;

    for b in 0..batch {
        for h in 0..num_heads {
            let kv_h = h / heads_per_group;
            for s in 0..seq_len {
                let q_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                let q_vec = &q[q_offset..q_offset + head_dim];

                let cache_offset = kv_len - seq_len;
                let causal_limit = cache_offset + s;
                let window_start = match window {
                    Some(w) if causal_limit >= w => causal_limit - w + 1,
                    _ => 0,
                };

                let mut scores = vec![0.0f32; kv_len];
                for (kv_s, score) in scores.iter_mut().enumerate() {
                    if kv_s > causal_limit || kv_s < window_start {
                        *score = f32::NEG_INFINITY;
                        continue;
                    }
                    let k_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
                    let k_vec = &k[k_offset..k_offset + head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let raw = dot * scale;
                    *score = (raw / cap).tanh() * cap;
                }

                let mut max_score = f32::NEG_INFINITY;
                for &s in &scores {
                    if s > max_score {
                        max_score = s;
                    }
                }

                let sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores, max_score);

                let inv_sum = (1.0 / sum) as f32;
                for s in &mut scores {
                    *s *= inv_sum;
                }

                let o_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                for d in 0..head_dim {
                    let mut val = 0.0f32;
                    for (kv_s, &score) in scores.iter().enumerate() {
                        let v_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim + d;
                        val += score * v[v_offset];
                    }
                    output[o_offset + d] = val;
                }
            }
        }
    }

    Ok(())
}

// -- Flash attention (tiled online softmax, parameterized by dot product) ---

#[cfg(feature = "cpu")]
const FLASH_BC: usize = 32;

#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
fn flash_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    dot_fn: fn(&[f32], &[f32]) -> f32,
) -> Result<()> {
    let heads_per_group = num_heads / num_kv_heads;

    for b in 0..batch {
        for h in 0..num_heads {
            let kv_h = h / heads_per_group;
            for s in 0..seq_len {
                let q_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                let q_vec = &q[q_offset..q_offset + head_dim];

                let cache_offset = kv_len - seq_len;
                let causal_limit = cache_offset + s;

                let mut o_acc = vec![0.0f32; head_dim];
                let mut row_max = f32::NEG_INFINITY;
                let mut row_sum = 0.0f32;

                let num_tiles = kv_len.div_ceil(FLASH_BC);
                for tile in 0..num_tiles {
                    let tile_start = tile * FLASH_BC;
                    let tile_end = (tile_start + FLASH_BC).min(kv_len);

                    let mut tile_max = f32::NEG_INFINITY;
                    let mut tile_scores = vec![0.0f32; tile_end - tile_start];

                    for (i, kv_s) in (tile_start..tile_end).enumerate() {
                        if kv_s > causal_limit {
                            tile_scores[i] = f32::NEG_INFINITY;
                            continue;
                        }
                        let k_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
                        let k_vec = &k[k_offset..k_offset + head_dim];
                        tile_scores[i] = dot_fn(q_vec, k_vec) * scale;
                        if tile_scores[i] > tile_max {
                            tile_max = tile_scores[i];
                        }
                    }

                    if tile_max == f32::NEG_INFINITY {
                        continue;
                    }

                    let new_max = row_max.max(tile_max);
                    let correction = if row_max > f32::NEG_INFINITY {
                        crate::portable_math::portable_exp(row_max - new_max)
                    } else {
                        0.0
                    };

                    for val in &mut o_acc {
                        *val *= correction;
                    }
                    row_sum *= correction;

                    let mut tile_sum = 0.0f32;
                    for score in &mut tile_scores {
                        if *score > f32::NEG_INFINITY {
                            *score = crate::portable_math::portable_exp(*score - new_max);
                        } else {
                            *score = 0.0;
                        }
                        tile_sum += *score;
                    }

                    for (i, kv_s) in (tile_start..tile_end).enumerate() {
                        let w = tile_scores[i];
                        if w == 0.0 {
                            continue;
                        }
                        let v_base = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
                        for d in 0..head_dim {
                            o_acc[d] += w * v[v_base + d];
                        }
                    }

                    row_sum += tile_sum;
                    row_max = new_max;
                }

                let o_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                let inv_sum = if row_sum > 0.0 { 1.0 / row_sum } else { 0.0 };
                for d in 0..head_dim {
                    output[o_offset + d] = o_acc[d] * inv_sum;
                }
            }
        }
    }

    Ok(())
}

// -- Paged (block-table) attention reference ---------------------------------
//
// CPU reference for the paged attention kernel (plan p20): the same
// online-softmax tile loop as `flash_attention`, but the inner K/V loads
// resolve logical token positions through a block table into a paged pool
// instead of reading a contiguous cache.  This is the DualPipeline
// reference the GPU paged kernel is graded against, and the arithmetic
// `paged_row_offset` below is the Kani/Verus target (it mirrors the
// cutile gather's sparse index chain: token -> divi block_idx -> page-id
// -> page*block_size + remi offset -> *n_kv_heads + kv_head).

/// Resolve the flat element offset of one K/V row in a paged pool.
///
/// Pool layout (matches `PagedKvCache` and the GPU interleaved cache):
/// `[page, token_in_page, kv_head, head_dim]`, so the row for (token,
/// kv_h) starts at `(page * block_size + token % block_size) * stride +
/// kv_h * head_dim` where `stride = num_kv_heads * head_dim`.
///
/// Kani: `paged_row_offset_in_bounds`; Verus:
/// `paged_attention::lemma_paged_offset_in_bounds`.
#[inline]
pub fn paged_row_offset(
    block_table: &[u32],
    block_size: usize,
    stride: usize,
    token: usize,
    kv_h: usize,
    head_dim: usize,
) -> usize {
    let block_idx = token / block_size;
    let page = block_table[block_idx] as usize;
    let block_offset = token % block_size;
    (page * block_size + block_offset) * stride + kv_h * head_dim
}

/// Block-table flash attention (single sequence, the PagedKvCache shape).
///
/// Same tile loop, causal mask, and online-softmax update order as
/// `flash_attention` with batch == 1 -- with an identity block table and
/// an in-order pool the two are bitwise identical (validated by
/// `test_paged_attention_identity_and_shuffled_match_flash`).  Ragged last
/// pages need no special handling: `kv_len` bounds the tile loop exactly as
/// in the contiguous reference.
fn paged_flash_attention(
    q: &[f32],
    k_pages: &[f32],
    v_pages: &[f32],
    block_table: &[u32],
    block_size: usize,
    output: &mut [f32],
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    softcap: f32,
    window: Option<usize>,
    dot_fn: fn(&[f32], &[f32]) -> f32,
) -> Result<()> {
    if block_size == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(crate::KernelError::InvalidConfig(
            "paged_flash_attention: zero block_size/num_kv_heads/head_dim".into(),
        ));
    }
    let stride = num_kv_heads * head_dim;
    let num_blocks_needed = kv_len.div_ceil(block_size);
    if block_table.len() < num_blocks_needed {
        return Err(crate::KernelError::InvalidConfig(format!(
            "paged_flash_attention: block table covers {} blocks, kv_len {kv_len} needs {num_blocks_needed}",
            block_table.len()
        )));
    }
    let pool_len = num_blocks_needed * block_size * stride;
    if k_pages.len() < pool_len || v_pages.len() < pool_len {
        return Err(crate::KernelError::InvalidConfig(format!(
            "paged_flash_attention: pool len {}/{}, need {pool_len}",
            k_pages.len(),
            v_pages.len()
        )));
    }

    let heads_per_group = num_heads / num_kv_heads;

    for h in 0..num_heads {
        let kv_h = h / heads_per_group;
        for s in 0..seq_len {
            let q_offset = (s * num_heads + h) * head_dim;
            let q_vec = &q[q_offset..q_offset + head_dim];

            let cache_offset = kv_len - seq_len;
            let causal_limit = cache_offset + s;
            // SWA window (the naive_attention_ggml mask verbatim — the
            // R4b pattern threaded to the paged f32 twin): rows below
            // window_start are masked to -inf, never dereferenced.
            let window_start = match window {
                Some(w) if causal_limit >= w => causal_limit - w + 1,
                _ => 0,
            };

            let mut o_acc = vec![0.0f32; head_dim];
            let mut row_max = f32::NEG_INFINITY;
            let mut row_sum = 0.0f32;

            let num_tiles = kv_len.div_ceil(FLASH_BC);
            for tile in 0..num_tiles {
                let tile_start = tile * FLASH_BC;
                let tile_end = (tile_start + FLASH_BC).min(kv_len);
                // Whole tiles below window_start are all-masked: the
                // per-row mask below would leave tile_max at -inf and the
                // existing guard would skip the tile -- skip it here
                // before the tile buffer is allocated.
                if window_start >= tile_end {
                    continue;
                }

                let mut tile_max = f32::NEG_INFINITY;
                let mut tile_scores = vec![0.0f32; tile_end - tile_start];

                for (i, kv_s) in (tile_start..tile_end).enumerate() {
                    if kv_s > causal_limit || kv_s < window_start {
                        tile_scores[i] = f32::NEG_INFINITY;
                        continue;
                    }
                    let k_offset =
                        paged_row_offset(block_table, block_size, stride, kv_s, kv_h, head_dim);
                    let k_vec = &k_pages[k_offset..k_offset + head_dim];
                    tile_scores[i] = dot_fn(q_vec, k_vec) * scale;
                    // Gemma-2 logit softcapping: tanh(score/cap)*cap on the
                    // SCALED scores, before the softmax (same site as
                    // naive_attention_ggml_softcap / the GPU kernel).
                    if softcap > 0.0 {
                        tile_scores[i] = softcap * (tile_scores[i] / softcap).tanh();
                    }
                    if tile_scores[i] > tile_max {
                        tile_max = tile_scores[i];
                    }
                }

                if tile_max == f32::NEG_INFINITY {
                    continue;
                }

                let new_max = row_max.max(tile_max);
                let correction = if row_max > f32::NEG_INFINITY {
                    crate::portable_math::portable_exp(row_max - new_max)
                } else {
                    0.0
                };

                for val in &mut o_acc {
                    *val *= correction;
                }
                row_sum *= correction;

                let mut tile_sum = 0.0f32;
                for score in &mut tile_scores {
                    if *score > f32::NEG_INFINITY {
                        *score = crate::portable_math::portable_exp(*score - new_max);
                    } else {
                        *score = 0.0;
                    }
                    tile_sum += *score;
                }

                for (i, kv_s) in (tile_start..tile_end).enumerate() {
                    let w = tile_scores[i];
                    if w == 0.0 {
                        continue;
                    }
                    let v_base =
                        paged_row_offset(block_table, block_size, stride, kv_s, kv_h, head_dim);
                    for d in 0..head_dim {
                        o_acc[d] += w * v_pages[v_base + d];
                    }
                }

                row_sum += tile_sum;
                row_max = new_max;
            }

            let o_offset = (s * num_heads + h) * head_dim;
            let inv_sum = if row_sum > 0.0 { 1.0 / row_sum } else { 0.0 };
            for d in 0..head_dim {
                output[o_offset + d] = o_acc[d] * inv_sum;
            }
        }
    }

    Ok(())
}

/// CPU paged attention: the DualPipeline reference for the GPU paged
/// attention kernel (plan p20), and the ENGINE's CPU paged path -- reads
/// the paged pool through the block table directly (no k_contiguous/
/// v_contiguous materialization).  Not an `Attention` impl -- the paged
/// pool and block table are extra inputs the trait does not carry.
#[cfg(feature = "cpu")]
pub struct CpuPagedAttention;

#[cfg(feature = "cpu")]
impl CpuPagedAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged(
        &self,
        q: &[f32],
        k_pages: &[f32],
        v_pages: &[f32],
        block_table: &[u32],
        block_size: usize,
        output: &mut [f32],
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        softcap: f32,
        window: Option<usize>,
    ) -> Result<()> {
        paged_flash_attention(
            q,
            k_pages,
            v_pages,
            block_table,
            block_size,
            output,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            softcap,
            window,
            dot_f32,
        )
    }
}

// -- ALiBi slope computation -----------------------------------------------
//
// Translated from ggml's ggml_compute_forward_soft_max_f32 (ops.cpp:5348-5370).
// For n_heads heads with max_bias > 0:
//   n_head_log2 = 1 << floor(log2(n_heads))
//   m0 = 2^(-max_bias / n_head_log2)
//   m1 = 2^(-max_bias / 2 / n_head_log2)
//   slope(h) = m0^(h+1)                    if h < n_head_log2
//            = m1^(2*(h-n_head_log2)+1)     otherwise

#[cfg(feature = "cpu")]
pub fn alibi_slopes(n_heads: usize, max_bias: f32) -> Vec<f32> {
    if max_bias <= 0.0 || n_heads == 0 {
        return vec![1.0; n_heads];
    }
    let n_head_log2 = 1u32 << (n_heads as f32).log2().floor() as u32;
    let m0 = 2.0f32.powf(-max_bias / n_head_log2 as f32);
    let m1 = 2.0f32.powf(-max_bias / 2.0 / n_head_log2 as f32);

    (0..n_heads)
        .map(|h| {
            if (h as u32) < n_head_log2 {
                m0.powf(h as f32 + 1.0)
            } else {
                m1.powf(2.0 * (h as u32 - n_head_log2) as f32 + 1.0)
            }
        })
        .collect()
}

// -- Masked attention with ALiBi ------------------------------------------
//
// Supports:
// - Additive mask: mask[q_pos * kv_len + k_pos] added to score before softmax
// - ALiBi slopes: slope[h] * (k_pos - q_pos) added to score
// - Both: mask + alibi combined
// - Neither: falls back to causal masking
//
// Uses ggml-compatible softmax: f64 sum accumulation, ggml_exp.

#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
pub fn naive_attention_masked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    mask: Option<&[f32]>,
    slopes: Option<&[f32]>,
    window: Option<usize>,
) -> Result<()> {
    let heads_per_group = num_heads / num_kv_heads;
    let has_mask = mask.is_some();

    for b in 0..batch {
        for h in 0..num_heads {
            let kv_h = h / heads_per_group;
            let slope = slopes.map_or(0.0, |s| s[h]);

            for s in 0..seq_len {
                let q_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                let q_vec = &q[q_offset..q_offset + head_dim];

                let cache_offset = kv_len - seq_len;
                let q_pos = cache_offset + s;
                let causal_limit = q_pos;
                let window_start = match window {
                    Some(w) if causal_limit >= w => causal_limit - w + 1,
                    _ => 0,
                };

                let mut scores = vec![0.0f32; kv_len];
                for (kv_s, score) in scores.iter_mut().enumerate() {
                    if has_mask {
                        let mask_val = mask.unwrap()[s * kv_len + kv_s];
                        if mask_val == f32::NEG_INFINITY {
                            *score = f32::NEG_INFINITY;
                            continue;
                        }
                    } else if kv_s > causal_limit || kv_s < window_start {
                        *score = f32::NEG_INFINITY;
                        continue;
                    }

                    let k_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
                    let k_vec = &k[k_offset..k_offset + head_dim];

                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    *score = dot * scale;

                    if has_mask {
                        *score += mask.unwrap()[s * kv_len + kv_s];
                    }

                    if slopes.is_some() {
                        *score += slope * (kv_s as f32 - q_pos as f32);
                    }
                }

                let mut max_score = f32::NEG_INFINITY;
                for &sc in &scores {
                    if sc > max_score {
                        max_score = sc;
                    }
                }

                let sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores, max_score);

                let inv_sum = (1.0 / sum) as f32;
                for sc in &mut scores {
                    *sc *= inv_sum;
                }

                let o_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
                for d in 0..head_dim {
                    let mut val = 0.0f32;
                    for (kv_s, &score) in scores.iter().enumerate() {
                        let v_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim + d;
                        val += score * v[v_offset];
                    }
                    output[o_offset + d] = val;
                }
            }
        }
    }

    Ok(())
}

/// Decode-only attention for a range of heads [head_start, head_end).
/// Pre-allocated scores buffer avoids per-head allocation.
/// seq_len MUST be 1 (decode). For parallelize-across-heads from the decode loop.
#[cfg(feature = "cpu")]
pub fn attention_decode_heads(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    scores: &mut [f32],
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    head_start: usize,
    head_end: usize,
) {
    let heads_per_group = num_heads / num_kv_heads;

    for h in head_start..head_end {
        let kv_h = h / heads_per_group;
        let q_offset = h * head_dim;
        let q_vec = &q[q_offset..q_offset + head_dim];

        let scores = &mut scores[..kv_len];

        // QK: AVX2 vec_dot_f32 replaces scalar d-loop (4x8-wide FMA for head_dim=128)
        for kv_s in 0..kv_len {
            let k_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            let k_vec = &k[k_offset..k_offset + head_dim];
            scores[kv_s] = crate::ggml::vec_llama::vec_dot_f32(q_vec, k_vec) * scale;
        }

        let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(scores, max_score);
        let inv_sum = (1.0 / sum) as f32;
        for s in scores.iter_mut() {
            *s *= inv_sum;
        }

        // AV: AXPY pattern -- outer loop over kv_s (contiguous v_row), inner AVX2 fmadd.
        // Matches llama.cpp's ggml_vec_mad_f32 (4x8-wide fmadd per iteration).
        let o_offset = h * head_dim;
        let out_row = &mut output[o_offset..o_offset + head_dim];
        for x in out_row.iter_mut() {
            *x = 0.0;
        }

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        for (kv_s, &score) in scores.iter().enumerate() {
            let v_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            let v_row = &v[v_offset..v_offset + head_dim];
            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    axpy_avx2(out_row, v_row, score);
                }
            } else {
                for d in 0..head_dim {
                    out_row[d] += score * v_row[d];
                }
            }
        }
    }
}

/// AVX2 AXPY: out[d] += scale * src[d] for n elements (matching llama.cpp's ggml_vec_mad_f32).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(out: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    debug_assert_eq!(n, src.len());
    let sv = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 32 <= n {
        let o0 = _mm256_loadu_ps(out.as_ptr().add(i));
        let o1 = _mm256_loadu_ps(out.as_ptr().add(i + 8));
        let o2 = _mm256_loadu_ps(out.as_ptr().add(i + 16));
        let o3 = _mm256_loadu_ps(out.as_ptr().add(i + 24));
        let r0 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(src.as_ptr().add(i)), o0);
        let r1 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(src.as_ptr().add(i + 8)), o1);
        let r2 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(src.as_ptr().add(i + 16)), o2);
        let r3 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(src.as_ptr().add(i + 24)), o3);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), r0);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 8), r1);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 16), r2);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 24), r3);
        i += 32;
    }
    while i < n {
        out[i] += scale * src[i];
        i += 1;
    }
}

/// AVX-512 AXPY (SCAFFOLD SIMD R1-③): out[d] += scale * src[d], the
/// faithful translation of ggml_vec_mad_f32's GGML_F32x16 arm (vec.h:319
/// at the pin; STEP 64, ARR 4, fmadd, plain mul+add leftovers). Call ONLY
/// behind a verified `is_x86_feature_detected!("avx512f")` probe.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_avx512(out: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    debug_assert_eq!(n, src.len());
    let sv = _mm512_set1_ps(scale);
    let mut i = 0;
    while i + 64 <= n {
        let o0 = _mm512_loadu_ps(out.as_ptr().add(i));
        let o1 = _mm512_loadu_ps(out.as_ptr().add(i + 16));
        let o2 = _mm512_loadu_ps(out.as_ptr().add(i + 32));
        let o3 = _mm512_loadu_ps(out.as_ptr().add(i + 48));
        let r0 = _mm512_fmadd_ps(sv, _mm512_loadu_ps(src.as_ptr().add(i)), o0);
        let r1 = _mm512_fmadd_ps(sv, _mm512_loadu_ps(src.as_ptr().add(i + 16)), o1);
        let r2 = _mm512_fmadd_ps(sv, _mm512_loadu_ps(src.as_ptr().add(i + 32)), o2);
        let r3 = _mm512_fmadd_ps(sv, _mm512_loadu_ps(src.as_ptr().add(i + 48)), o3);
        _mm512_storeu_ps(out.as_mut_ptr().add(i), r0);
        _mm512_storeu_ps(out.as_mut_ptr().add(i + 16), r1);
        _mm512_storeu_ps(out.as_mut_ptr().add(i + 32), r2);
        _mm512_storeu_ps(out.as_mut_ptr().add(i + 48), r3);
        i += 64;
    }
    while i < n {
        out[i] += scale * src[i];
        i += 1;
    }
}

/// SIMD f16->f32 dot product: q[f32] * k[f16], head_dim elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dot_f32_f16(q: &[f32], k_f16: *const u16, head_dim: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut d = 0;
    while d + 8 <= head_dim {
        let h = _mm_loadu_si128(k_f16.add(d) as *const __m128i);
        let kv = _mm256_cvtph_ps(h);
        let qv = _mm256_loadu_ps(q.as_ptr().add(d));
        acc = _mm256_fmadd_ps(qv, kv, acc);
        d += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// NEON version: 4-wide f16->f32 convert + FMA accumulate.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_f32_f16(q: &[f32], k_f16: *const u16, head_dim: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_f32(0.0);
    let mut d = 0;
    while d + 4 <= head_dim {
        let kv = vcvt_f32_f16(vld1_f16(k_f16.add(d) as *const f16));
        let qv = vld1q_f32(q.as_ptr().add(d));
        acc = vfmaq_f32(acc, qv, kv);
        d += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while d < head_dim {
        let kf = half::f16::from_bits(*k_f16.add(d)).to_f32();
        sum += q[d] * kf;
        d += 1;
    }
    sum
}

/// SIMD weighted sum: output[d] += score * v_f16[offset+d] for head_dim elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn weighted_add_f16(output: &mut [f32], v_f16: *const u16, score: f32, head_dim: usize) {
    use std::arch::x86_64::*;
    let sv = _mm256_set1_ps(score);
    let mut d = 0;
    while d + 8 <= head_dim {
        let h = _mm_loadu_si128(v_f16.add(d) as *const __m128i);
        let vv = _mm256_cvtph_ps(h);
        let ov = _mm256_loadu_ps(output.as_ptr().add(d));
        _mm256_storeu_ps(output.as_mut_ptr().add(d), _mm256_fmadd_ps(sv, vv, ov));
        d += 8;
    }
}

/// NEON version: 4-wide f16->f32 convert + FMA accumulate.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn weighted_add_f16(output: &mut [f32], v_f16: *const u16, score: f32, head_dim: usize) {
    use std::arch::aarch64::*;
    let sv = vdupq_n_f32(score);
    let mut d = 0;
    while d + 4 <= head_dim {
        let vv = vcvt_f32_f16(vld1_f16(v_f16.add(d) as *const f16));
        let ov = vld1q_f32(output.as_ptr().add(d));
        vst1q_f32(output.as_mut_ptr().add(d), vfmaq_f32(ov, sv, vv));
        d += 4;
    }
    while d < head_dim {
        let vf = half::f16::from_bits(*v_f16.add(d)).to_f32();
        output[d] += score * vf;
        d += 1;
    }
}

pub fn attention_decode_heads_f16kv(
    q: &[f32],
    k_f16: &[u16],
    v_f16: &[u16],
    output: &mut [f32],
    scores: &mut [f32],
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    head_start: usize,
    head_end: usize,
) {
    let heads_per_group = num_heads / num_kv_heads;

    for h in head_start..head_end {
        let kv_h = h / heads_per_group;
        let q_offset = h * head_dim;
        let q_vec = &q[q_offset..q_offset + head_dim];

        let scores = &mut scores[..kv_len];
        for kv_s in 0..kv_len {
            let k_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            scores[kv_s] =
                unsafe { dot_f32_f16(q_vec, k_f16.as_ptr().add(k_offset), head_dim) } * scale;
        }

        let mut max_score = f32::NEG_INFINITY;
        for &s in scores.iter() {
            if s > max_score {
                max_score = s;
            }
        }

        let sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(scores, max_score);
        let inv_sum = (1.0 / sum) as f32;
        for s in scores.iter_mut() {
            *s *= inv_sum;
        }

        let o_offset = h * head_dim;
        let out_slice = &mut output[o_offset..o_offset + head_dim];
        for d in out_slice.iter_mut() {
            *d = 0.0;
        }
        for (kv_s, &score) in scores.iter().enumerate() {
            let v_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            unsafe { weighted_add_f16(out_slice, v_f16.as_ptr().add(v_offset), score, head_dim) };
        }
    }
}

/// Like `attention_decode_heads_f16kv` but q and output are sub-slices starting
/// at `head_start * head_dim`. Enables each thread to own a disjoint output slice
/// (no aliased &mut across threads). The GQA kv_h mapping uses absolute head
/// indices (head_start..head_end) against the full num_heads / num_kv_heads.
pub fn attention_decode_heads_f16kv_offset(
    q: &[f32], // full q starting at q[head_start * head_dim]
    k_f16: &[u16],
    v_f16: &[u16],
    output: &mut [f32], // partial: output[0] = attn_out[head_start * head_dim]
    scores: &mut [f32],
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    head_start: usize,
    head_end: usize,
) {
    let heads_per_group = num_heads / num_kv_heads;
    let q_base = head_start * head_dim;

    for h in head_start..head_end {
        let kv_h = h / heads_per_group;
        let q_offset = h * head_dim - q_base;
        let q_vec = &q[q_offset..q_offset + head_dim];

        let scores = &mut scores[..kv_len];
        for kv_s in 0..kv_len {
            let k_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            scores[kv_s] =
                unsafe { dot_f32_f16(q_vec, k_f16.as_ptr().add(k_offset), head_dim) } * scale;
        }

        let mut max_score = f32::NEG_INFINITY;
        for &s in scores.iter() {
            if s > max_score {
                max_score = s;
            }
        }

        let sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(scores, max_score);
        let inv_sum = (1.0 / sum) as f32;
        for s in scores.iter_mut() {
            *s *= inv_sum;
        }

        let o_offset = h * head_dim - q_base;
        let out_slice = &mut output[o_offset..o_offset + head_dim];
        for d in out_slice.iter_mut() {
            *d = 0.0;
        }
        for (kv_s, &score) in scores.iter().enumerate() {
            let v_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            unsafe { weighted_add_f16(out_slice, v_f16.as_ptr().add(v_offset), score, head_dim) };
        }
    }
}

/// Compute attention for one query head (decode, seq_len=1).
///
/// kv_start: first KV position to include (positions < kv_start get -inf, for sliding window).
/// kv_h: GQA key/value head index.
#[cfg(feature = "cpu")]
#[inline(always)]
fn decode_one_head(
    q_head: &[f32],
    k: &[f32],
    v: &[f32],
    out_head: &mut [f32],
    scores: &mut [f32],
    kv_start: usize,
    kv_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    kv_h: usize,
) {
    for kv_s in 0..kv_len {
        if kv_s < kv_start {
            scores[kv_s] = f32::NEG_INFINITY;
        } else {
            let k_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            scores[kv_s] =
                crate::ggml::vec_llama::vec_dot_f32(q_head, &k[k_offset..k_offset + head_dim])
                    * scale;
        }
    }

    let max_score = scores[..kv_len]
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores[..kv_len], max_score);
    let inv_sum = (1.0 / sum) as f32;
    for s in &mut scores[..kv_len] {
        *s *= inv_sum;
    }

    for d in out_head.iter_mut() {
        *d = 0.0;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    for (kv_s, &score) in scores[..kv_len].iter().enumerate() {
        let v_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
        let v_row = &v[v_offset..v_offset + head_dim];
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                axpy_avx2(out_head, v_row, score);
            }
        } else {
            for d in 0..head_dim {
                out_head[d] += score * v_row[d];
            }
        }
    }
}

/// Bit-identical PARALLEL twin of `naive_attention` (TP round 26): the
/// (batch, head, seq) items are fully independent, so the inference
/// pool partitions them; each item computes EXACTLY the naive body —
/// same scores vector including the masked NEG_INF entries, same
/// softmax call, same V accumulation order — so every gate fingerprint
/// computed through `naive_attention` is preserved by construction.
/// WHY: the sharded TP forward ran the single-threaded reference at
/// prefill shapes and a 512-token chunk took ~9s (the dominant serving
/// wall; found in round 26's measurement — decode was already parallel
/// via `par_attention_decode`).
///
/// SCAFFOLD SIMD R1-②③ (2026-12-21c): the per-item work carries the two
/// SIMD levers behind their own bisect arms. The BISECTED configuration
/// (both levers off, or a host without the probed SIMD class) remains
/// bit-identical to `naive_attention` by construction: ②'s scalar arm is
/// the same strict `dot_f32`, and ③'s kv-major scalar accumulation is
/// the loop-interchange of the original d-major form — per element d the
/// additions happen in the same ascending-kv order with the same
/// products, so the bits are identical (pinned by test). The ARMED
/// configuration is a REASSOCIATION class change (lane-accumulated FMA
/// folds): banded against the scalar reference, never bit-exact, and
/// every downstream fingerprint computed through the armed path shifts
/// class — the TP re-baselining discipline covers this.
#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
pub fn par_attention_prefill(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window: Option<usize>,
) {
    let items = batch * num_heads * seq_len;
    if items <= 1 || kv_len < 64 {
        // Not worth the pool round-trip; run the original single-threaded
        // body (identical numerics).
        naive_attention(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            window,
            dot_f32,
        )
        .ok();
        return;
    }
    // Resolve the ②③ arms ONCE per call (the OnceLock bisects cache the
    // env; the CPU probes are host classes), count the arm that serves,
    // then run the forced body. The counters bump once per attention
    // call — never per item (millions of items per forward would put
    // atomics in the hot loop).
    let simd_class = prefill_simd_class();
    let dot_arm = if attn_dot_simd_enabled() && simd_class.is_some() {
        PrefillDotArm::Simd
    } else {
        PrefillDotArm::ScalarSeq
    };
    let v_arm = if attn_v_axpy_enabled() && simd_class.is_some() {
        PrefillVArm::KvMajorSimd
    } else {
        PrefillVArm::KvMajorScalar
    };
    match dot_arm {
        PrefillDotArm::Simd => PAR_PREFILL_DOT_SIMD_CALLS.fetch_add(1, Ordering::Relaxed),
        PrefillDotArm::ScalarSeq => PAR_PREFILL_DOT_SCALAR_CALLS.fetch_add(1, Ordering::Relaxed),
    };
    match v_arm {
        PrefillVArm::KvMajorSimd => PAR_PREFILL_V_SIMD_CALLS.fetch_add(1, Ordering::Relaxed),
        PrefillVArm::KvMajorScalar => PAR_PREFILL_V_SCALAR_CALLS.fetch_add(1, Ordering::Relaxed),
    };
    par_attention_prefill_forced(
        dot_arm,
        v_arm,
        simd_class,
        q,
        k,
        v,
        output,
        batch,
        seq_len,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
        scale,
        window,
    );
}

/// The ② lever: the per-item QK dot.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum PrefillDotArm {
    /// The strict f32-sequential reference (`dot_f32`) — the arm every
    /// standing prefill fingerprint was computed with.
    ScalarSeq,
    /// `vec_llama`'s SIMD dispatch: the AVX2 4x8-unroll arm, or the
    /// AVX-512 x16 arm on 512-capable hosts. REASSOCIATION class (same
    /// products, lane-accumulated fold; the C-vector oracle measures the
    /// AVX2 arm at <= 1 ulp vs ggml's own compiled fold).
    Simd,
}

/// The ③ lever: the V accumulation.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum PrefillVArm {
    /// kv-major contiguous scalar — the loop-interchange of the original
    /// d-major strided form; bit-identical per element (pinned by test),
    /// 45x the memory locality of the d-major walk.
    KvMajorScalar,
    /// kv-major contiguous axpy through the FMA arms (axpy_avx2 /
    /// axpy_avx512, the ggml_vec_mad_f32 translations) — REASSOCIATION
    /// class (fused single-rounding per element vs mul+add).
    KvMajorSimd,
}

/// The host's widest admitted SIMD class for the ②③ levers. `None` keeps
/// the scalar reference arms (non-x86 hosts, or every SIMD probe fails).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum PrefillSimdClass {
    /// AVX-512 x16 arms (fishtank's Zen 5). Opt-out:
    /// TEMPURA_NO_ATTN_AVX512=1 (isolates the 512-vs-256 sub-class).
    Avx512,
    /// AVX2 4x8 arms (the laptop class).
    Avx2,
}

static ATTN_DOT_SIMD_ENABLED: OnceLock<bool> = OnceLock::new();
static ATTN_V_AXPY_ENABLED: OnceLock<bool> = OnceLock::new();
static ATTN_AVX512_ENABLED: OnceLock<bool> = OnceLock::new();

fn attn_env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| v != "0").unwrap_or(false)
}

/// TEMPURA_NO_ATTN_DOT_SIMD=1: ② off — the scalar reference dot serves.
fn attn_dot_simd_enabled() -> bool {
    *ATTN_DOT_SIMD_ENABLED.get_or_init(|| !attn_env_flag("TEMPURA_NO_ATTN_DOT_SIMD"))
}

/// TEMPURA_NO_ATTN_V_AXPY=1: ③ off — the kv-major SCALAR accumulation
/// serves (bit-identical to the original d-major form).
fn attn_v_axpy_enabled() -> bool {
    *ATTN_V_AXPY_ENABLED.get_or_init(|| !attn_env_flag("TEMPURA_NO_ATTN_V_AXPY"))
}

fn attn_avx512_enabled() -> bool {
    *ATTN_AVX512_ENABLED.get_or_init(|| !attn_env_flag("TEMPURA_NO_ATTN_AVX512"))
}

/// Runtime-probed SIMD class for the ②③ lever arms (fma IS in the AVX2
/// enable set — both SIMD arms are FMA folds). SIGILL discipline: the
/// 512-bit fns only ever execute behind this probe.
pub fn prefill_simd_class() -> Option<PrefillSimdClass> {
    #[cfg(target_arch = "x86_64")]
    {
        if attn_avx512_enabled() && is_x86_feature_detected!("avx512f") {
            return Some(PrefillSimdClass::Avx512);
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Some(PrefillSimdClass::Avx2);
        }
        None
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

/// Reachability counters (the R1-① pattern), one bump per attention call
/// past the pool gate. The bisect children assert exact deltas in
/// isolation (--exact --test-threads=1).
pub static PAR_PREFILL_DOT_SIMD_CALLS: AtomicU64 = AtomicU64::new(0);
pub static PAR_PREFILL_DOT_SCALAR_CALLS: AtomicU64 = AtomicU64::new(0);
pub static PAR_PREFILL_V_SIMD_CALLS: AtomicU64 = AtomicU64::new(0);
pub static PAR_PREFILL_V_SCALAR_CALLS: AtomicU64 = AtomicU64::new(0);

/// The forced-arm twin body: the SAME per-item work `par_attention_prefill`
/// runs, with the ②③ arms pinned by parameter (in-process numerics proofs;
/// the env wiring proofs live in the child-process tests).
#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
pub fn par_attention_prefill_forced(
    dot_arm: PrefillDotArm,
    v_arm: PrefillVArm,
    simd_class: Option<PrefillSimdClass>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window: Option<usize>,
) {
    let heads_per_group = num_heads / num_kv_heads;
    let items = batch * num_heads * seq_len;
    let q_ptr = q.as_ptr();
    let k_ptr = k.as_ptr();
    let v_ptr = v.as_ptr();
    let out_ptr = output.as_mut_ptr();
    crate::inference_pool::par_run(items, move |start, end| {
        // Per-item scratch, allocated once per pool worker range.
        let mut scores = vec![0.0f32; kv_len];
        let mut softmax_in = vec![0.0f32; kv_len];
        for item in start..end {
            let b = item / (num_heads * seq_len);
            let rem = item % (num_heads * seq_len);
            let h = rem / seq_len;
            let s = rem % seq_len;
            let kv_h = h / heads_per_group;
            let q_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
            let q_vec = unsafe { std::slice::from_raw_parts(q_ptr.add(q_offset), head_dim) };
            let cache_offset = kv_len - seq_len;
            let causal_limit = cache_offset + s;
            let window_start = match window {
                Some(w) if causal_limit >= w => causal_limit - w + 1,
                _ => 0,
            };
            for (kv_s, score) in scores.iter_mut().enumerate() {
                if kv_s > causal_limit || kv_s < window_start {
                    *score = f32::NEG_INFINITY;
                    continue;
                }
                let k_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
                let k_vec = unsafe { std::slice::from_raw_parts(k_ptr.add(k_offset), head_dim) };
                *score = match dot_arm {
                    PrefillDotArm::ScalarSeq => dot_f32(q_vec, k_vec),
                    PrefillDotArm::Simd => match simd_class {
                        // x86-only fn: prefill_simd_class() is None on
                        // other arches so this arm never yields, but it
                        // must still COMPILE there (the aarch64 gap class
                        // -- the GB10 merge check found it, 2026-12-23e)
                        #[cfg(target_arch = "x86_64")]
                        Some(PrefillSimdClass::Avx512) => unsafe {
                            crate::ggml::vec_llama::vec_dot_f32_avx512_raw(q_vec, k_vec)
                        },
                        _ => crate::ggml::vec_llama::vec_dot_f32(q_vec, k_vec),
                    },
                } * scale;
            }
            softmax_in.copy_from_slice(&scores);
            crate::ggml::ops_llama::soft_max_rows_f32(&softmax_in, &mut scores, None, kv_len, 1.0);
            let o_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
            let out_row =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.add(o_offset), head_dim) };
            // ③: kv-major contiguous — out_row zeroed once, then one
            // contiguous V row fused in per kv step (the probe-H2 form,
            // the upstream KQV reduction order).
            for d in out_row.iter_mut() {
                *d = 0.0;
            }
            for (kv_s, &score) in scores.iter().enumerate() {
                let v_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
                let v_row = unsafe { std::slice::from_raw_parts(v_ptr.add(v_offset), head_dim) };
                match v_arm {
                    PrefillVArm::KvMajorScalar => {
                        for d in 0..head_dim {
                            out_row[d] += score * v_row[d];
                        }
                    }
                    PrefillVArm::KvMajorSimd => match simd_class {
                        #[cfg(target_arch = "x86_64")]
                        Some(PrefillSimdClass::Avx512) => unsafe {
                            axpy_avx512(out_row, v_row, score)
                        },
                        #[cfg(target_arch = "x86_64")]
                        Some(PrefillSimdClass::Avx2) => unsafe { axpy_avx2(out_row, v_row, score) },
                        _ => {
                            for d in 0..head_dim {
                                out_row[d] += score * v_row[d];
                            }
                        }
                    },
                }
            }
        }
    });
}

/// Parallel decode attention: dispatches `num_heads` heads across the staticpar pool.
///
/// Each head gets its own scores scratch region; output regions are non-overlapping.
/// kv_start: first KV step to attend to (0 = full cache, kv_len-w = sliding window of size w).
pub fn par_attention_decode(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output: &mut [f32],
    kv_start: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    // Only parallelize when seq_len is large enough to justify condvar overhead.
    // For seq_len < 64, sequential attention is faster (attention < 0.5ms, overhead ~20mus).
    if kv_len < 64 || num_heads <= 1 {
        // Sequential path: reuse the existing per-head functions.
        let heads_per_group = num_heads / num_kv_heads;
        let mut scores = vec![0.0f32; kv_len];
        for h in 0..num_heads {
            let kv_h = h / heads_per_group;
            let q_head = &q[h * head_dim..(h + 1) * head_dim];
            let out_head = &mut output[h * head_dim..(h + 1) * head_dim];
            // k/v are the full cache slices -- use actual slice length as bound
            decode_one_head(
                q_head,
                k,
                v,
                out_head,
                &mut scores,
                kv_start,
                kv_len,
                num_kv_heads,
                head_dim,
                scale,
                kv_h,
            );
        }
        return;
    }

    let mut scores_buf = vec![0.0f32; num_heads * kv_len];
    let q_ptr = q.as_ptr();
    let k_ptr = k.as_ptr();
    let v_ptr = v.as_ptr();
    let out_ptr = output.as_mut_ptr();
    let scores_ptr = scores_buf.as_mut_ptr();
    let heads_per_group = num_heads / num_kv_heads;
    // Verify the k/v slices are large enough for the full kv_len.
    let kv_slice_len = kv_len * num_kv_heads * head_dim;
    assert!(
        k.len() >= kv_slice_len,
        "k slice too small: {} < {}",
        k.len(),
        kv_slice_len
    );
    assert!(
        v.len() >= kv_slice_len,
        "v slice too small: {} < {}",
        v.len(),
        kv_slice_len
    );
    crate::inference_pool::par_run(num_heads, move |start, end| {
        for h in start..end {
            let kv_h = h / heads_per_group;
            let q_head = unsafe { std::slice::from_raw_parts(q_ptr.add(h * head_dim), head_dim) };
            let k_sl = unsafe { std::slice::from_raw_parts(k_ptr, kv_slice_len) };
            let v_sl = unsafe { std::slice::from_raw_parts(v_ptr, kv_slice_len) };
            let out_head =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.add(h * head_dim), head_dim) };
            let sc = unsafe { std::slice::from_raw_parts_mut(scores_ptr.add(h * kv_len), kv_len) };
            decode_one_head(
                q_head,
                k_sl,
                v_sl,
                out_head,
                sc,
                kv_start,
                kv_len,
                num_kv_heads,
                head_dim,
                scale,
                kv_h,
            );
        }
    });
}

/// Paged twin of [`decode_one_head`]: the SAME arithmetic in the SAME order
/// (vec_dot_f32 per row, fold max, vec_soft_max_f32_inplace, inv_sum scale,
/// axpy per row), with each K/V row resolved through the block table via
/// [`paged_row_offset`] instead of the contiguous
/// `(kv_s * num_kv_heads + kv_h) * head_dim`. Bit-exact vs the contiguous
/// kernel by construction: the addressed values and the op sequence are
/// identical, only the address computation differs.
///
/// `kv_start` is the contiguous twin's windowing bound (the m=1 SWA close,
/// 2026-12-22c): rows below it are masked to NEG_INF without a dot — the
/// same branch `decode_one_head` carries — so the paged windowed call is
/// bit-exact vs the contiguous windowed call (kv_start=0 reproduces the
/// standing full-cache class exactly).
#[cfg(feature = "cpu")]
#[inline(always)]
fn decode_one_head_paged(
    q_head: &[f32],
    k_pages: &[f32],
    v_pages: &[f32],
    block_table: &[u32],
    block_size: usize,
    out_head: &mut [f32],
    scores: &mut [f32],
    kv_start: usize,
    kv_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    kv_h: usize,
) {
    let stride = num_kv_heads * head_dim;
    for kv_s in 0..kv_len {
        if kv_s < kv_start {
            scores[kv_s] = f32::NEG_INFINITY;
            continue;
        }
        let k_offset = paged_row_offset(block_table, block_size, stride, kv_s, kv_h, head_dim);
        scores[kv_s] =
            crate::ggml::vec_llama::vec_dot_f32(q_head, &k_pages[k_offset..k_offset + head_dim])
                * scale;
    }

    let max_score = scores[..kv_len]
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum = crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores[..kv_len], max_score);
    let inv_sum = (1.0 / sum) as f32;
    for s in &mut scores[..kv_len] {
        *s *= inv_sum;
    }

    for d in out_head.iter_mut() {
        *d = 0.0;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    for (kv_s, &score) in scores[..kv_len].iter().enumerate() {
        let v_offset = paged_row_offset(block_table, block_size, stride, kv_s, kv_h, head_dim);
        let v_row = &v_pages[v_offset..v_offset + head_dim];
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                axpy_avx2(out_head, v_row, score);
            }
        } else {
            for d in 0..head_dim {
                out_head[d] += score * v_row[d];
            }
        }
    }
}

/// Paged twin of [`par_attention_decode`]. Reads the K/V pool through the
/// block table directly — no k_contiguous/v_contiguous materialization —
/// and is bit-exact vs the contiguous kernel by construction (see
/// [`decode_one_head_paged`]). `kv_start` carries the m=1 SWA window
/// (0 = full context, the standing paged-decode class; `kv_len - w` = the
/// windowed decode, bit-exact vs the contiguous windowed call).
#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
pub fn par_attention_decode_paged(
    q: &[f32],
    k_pages: &[f32],
    v_pages: &[f32],
    block_table: &[u32],
    block_size: usize,
    output: &mut [f32],
    kv_start: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    let heads_per_group = num_heads / num_kv_heads;
    if kv_len < 64 || num_heads <= 1 {
        let mut scores = vec![0.0f32; kv_len];
        for h in 0..num_heads {
            let kv_h = h / heads_per_group;
            let q_head = &q[h * head_dim..(h + 1) * head_dim];
            let out_head = &mut output[h * head_dim..(h + 1) * head_dim];
            decode_one_head_paged(
                q_head,
                k_pages,
                v_pages,
                block_table,
                block_size,
                out_head,
                &mut scores,
                kv_start,
                kv_len,
                num_kv_heads,
                head_dim,
                scale,
                kv_h,
            );
        }
        return;
    }

    let mut scores_buf = vec![0.0f32; num_heads * kv_len];
    let q_ptr = q.as_ptr();
    let k_ptr = k_pages.as_ptr();
    let v_ptr = v_pages.as_ptr();
    let bt_ptr = block_table.as_ptr();
    let bt_len = block_table.len();
    let k_len = k_pages.len();
    let v_len = v_pages.len();
    let out_ptr = output.as_mut_ptr();
    let scores_ptr = scores_buf.as_mut_ptr();
    crate::inference_pool::par_run(num_heads, move |start, end| {
        for h in start..end {
            let kv_h = h / heads_per_group;
            let q_head = unsafe { std::slice::from_raw_parts(q_ptr.add(h * head_dim), head_dim) };
            let k_sl = unsafe { std::slice::from_raw_parts(k_ptr, k_len) };
            let v_sl = unsafe { std::slice::from_raw_parts(v_ptr, v_len) };
            let bt = unsafe { std::slice::from_raw_parts(bt_ptr, bt_len) };
            let out_head =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.add(h * head_dim), head_dim) };
            let sc = unsafe { std::slice::from_raw_parts_mut(scores_ptr.add(h * kv_len), kv_len) };
            decode_one_head_paged(
                q_head,
                k_sl,
                v_sl,
                bt,
                block_size,
                out_head,
                sc,
                kv_start,
                kv_len,
                num_kv_heads,
                head_dim,
                scale,
                kv_h,
            );
        }
    });
}

/// Process a range of (head, position) work items for prefill attention.
/// `item_start..item_end` indexes into `num_heads * seq_len` items where
/// item = head * seq_len + position. Uses pre-allocated `scores` buffer.
#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_items(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output_addr: usize,
    scores: &mut [f32],
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    item_start: usize,
    item_end: usize,
) {
    let heads_per_group = num_heads / num_kv_heads;

    for idx in item_start..item_end {
        let h = idx / seq_len;
        let s = idx % seq_len;
        let kv_h = h / heads_per_group;

        let q_offset = (s * num_heads + h) * head_dim;
        let q_vec = &q[q_offset..q_offset + head_dim];

        let cache_offset = kv_len - seq_len;
        let causal_limit = cache_offset + s;

        let scores = &mut scores[..kv_len];
        for (kv_s, score) in scores.iter_mut().enumerate() {
            if kv_s > causal_limit {
                *score = f32::NEG_INFINITY;
                continue;
            }
            let k_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            *score = dot_f32(q_vec, &k[k_offset..k_offset + head_dim]) * scale;
        }

        let mut max_score = f32::NEG_INFINITY;
        for &sc in &scores[..kv_len] {
            if sc > max_score {
                max_score = sc;
            }
        }

        let sum =
            crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores[..kv_len], max_score);
        let inv_sum = (1.0 / sum) as f32;
        for sc in &mut scores[..kv_len] {
            *sc *= inv_sum;
        }

        let o_offset = (s * num_heads + h) * head_dim;
        let out_sl = unsafe {
            std::slice::from_raw_parts_mut((output_addr as *mut f32).add(o_offset), head_dim)
        };
        for d in 0..head_dim {
            let mut val = 0.0f32;
            for (kv_s, &score) in scores[..kv_len].iter().enumerate() {
                let v_offset = (kv_s * num_kv_heads + kv_h) * head_dim + d;
                val += score * v[v_offset];
            }
            out_sl[d] = val;
        }
    }
}

pub fn attention_prefill_items_f16kv(
    q: &[f32],
    k_f16: &[u16],
    v_f16: &[u16],
    output_addr: usize,
    scores: &mut [f32],
    seq_len: usize,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    item_start: usize,
    item_end: usize,
) {
    let heads_per_group = num_heads / num_kv_heads;

    for idx in item_start..item_end {
        let h = idx / seq_len;
        let s = idx % seq_len;
        let kv_h = h / heads_per_group;

        let q_offset = (s * num_heads + h) * head_dim;
        let q_vec = &q[q_offset..q_offset + head_dim];

        let cache_offset = kv_len - seq_len;
        let causal_limit = cache_offset + s;

        let scores = &mut scores[..kv_len];
        for (kv_s, score) in scores.iter_mut().enumerate() {
            if kv_s > causal_limit {
                *score = f32::NEG_INFINITY;
                continue;
            }
            let k_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            *score = unsafe { dot_f32_f16(q_vec, k_f16.as_ptr().add(k_offset), head_dim) } * scale;
        }

        let mut max_score = f32::NEG_INFINITY;
        for &sc in &scores[..kv_len] {
            if sc > max_score {
                max_score = sc;
            }
        }

        let sum =
            crate::ggml::vec_llama::vec_soft_max_f32_inplace(&mut scores[..kv_len], max_score);
        let inv_sum = (1.0 / sum) as f32;
        for sc in &mut scores[..kv_len] {
            *sc *= inv_sum;
        }

        let o_offset = (s * num_heads + h) * head_dim;
        let out_sl = unsafe {
            std::slice::from_raw_parts_mut((output_addr as *mut f32).add(o_offset), head_dim)
        };
        for d in out_sl.iter_mut() {
            *d = 0.0;
        }
        for (kv_s, &score) in scores[..kv_len].iter().enumerate() {
            let v_offset = (kv_s * num_kv_heads + kv_h) * head_dim;
            unsafe { weighted_add_f16(out_sl, v_f16.as_ptr().add(v_offset), score, head_dim) };
        }
    }
}

// -- Concrete CPU attention structs -----------------------------------------

#[cfg(feature = "cpu")]
pub struct CpuAttentionGgml;

#[cfg(feature = "cpu")]
impl Attention for CpuAttentionGgml {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if seq_len > 1 && batch == 1 {
            return optimized_attention_ggml(
                q,
                k,
                v,
                output,
                batch,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                None,
            );
        }
        if seq_len == 1 && batch == 1 {
            par_attention_decode(
                q,
                k,
                v,
                output,
                0,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            );
            return Ok(());
        }
        naive_attention_ggml(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            None,
        )
    }

    fn forward_windowed(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        window_size: usize,
    ) -> Result<()> {
        if seq_len == 1 && batch == 1 {
            let kv_start = kv_len.saturating_sub(window_size);
            par_attention_decode(
                q,
                k,
                v,
                output,
                kv_start,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            );
            return Ok(());
        }
        naive_attention_ggml(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            Some(window_size),
        )
    }
}

/// GGML attention with logit softcapping: tanh(score/cap)*cap before softmax.
/// Used by Gemma 2 and similar models.
#[cfg(feature = "cpu")]
pub struct CpuAttentionSoftcap {
    pub cap: f32,
}

#[cfg(feature = "cpu")]
impl CpuAttentionSoftcap {
    pub fn new(cap: f32) -> Self {
        Self { cap }
    }
}

#[cfg(feature = "cpu")]
impl Attention for CpuAttentionSoftcap {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        naive_attention_ggml_softcap(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            None,
            self.cap,
        )
    }

    fn forward_windowed(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        window_size: usize,
    ) -> Result<()> {
        naive_attention_ggml_softcap(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            Some(window_size),
            self.cap,
        )
    }
}

/// ALiBi-aware attention with optional additive mask support.
///
/// Computes per-head ALiBi slopes from `max_bias` (ggml convention).
/// When `max_bias > 0`, adds `slope[h] * (k_pos - q_pos)` to each score.
/// Accepts an optional additive mask that replaces built-in causal masking.
#[cfg(feature = "cpu")]
pub struct CpuAttentionAlibi {
    slopes: Vec<f32>,
}

#[cfg(feature = "cpu")]
impl CpuAttentionAlibi {
    pub fn new(n_heads: usize, max_bias: f32) -> Self {
        Self {
            slopes: alibi_slopes(n_heads, max_bias),
        }
    }

    pub fn slopes(&self) -> &[f32] {
        &self.slopes
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_masked(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        mask: Option<&[f32]>,
    ) -> Result<()> {
        naive_attention_masked(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            mask,
            Some(&self.slopes),
            None,
        )
    }
}

#[cfg(feature = "cpu")]
impl Attention for CpuAttentionAlibi {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        naive_attention_masked(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            None,
            Some(&self.slopes),
            None,
        )
    }

    fn forward_windowed(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        window_size: usize,
    ) -> Result<()> {
        naive_attention_masked(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            None,
            Some(&self.slopes),
            Some(window_size),
        )
    }
}

/// Attention with additive mask support (no ALiBi).
/// Mask shape: [seq_len, kv_len], additive (use -inf for masked positions).
/// When mask is None, applies causal masking as usual.
#[cfg(feature = "cpu")]
pub struct CpuAttentionMasked;

#[cfg(feature = "cpu")]
impl CpuAttentionMasked {
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_mask(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        mask: &[f32],
    ) -> Result<()> {
        naive_attention_masked(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            Some(mask),
            None,
            None,
        )
    }
}

#[cfg(feature = "cpu")]
impl Attention for CpuAttentionMasked {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        naive_attention_masked(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            None,
            None,
            None,
        )
    }
}

#[cfg(feature = "cpu")]
pub struct CpuAttention;

#[cfg(feature = "cpu")]
pub struct CpuAttentionF16;

#[cfg(feature = "cpu")]
pub struct CpuFlashAttention;

#[cfg(feature = "cpu")]
pub struct CpuFlashAttentionF16;

#[cfg(feature = "cpu")]
macro_rules! impl_cpu_attention {
    ($name:ident, $algo:ident, $dot:ident $(, $extra:expr)?) => {
        #[cfg(feature = "cpu")]
        impl Attention for $name {
            fn verification_tier(&self) -> crate::VerificationTier {
                crate::VerificationTier::Tested
            }

            fn forward(
                &self,
                q: &[f32], k: &[f32], v: &[f32], output: &mut [f32],
                batch: usize, seq_len: usize, kv_len: usize,
                num_heads: usize, num_kv_heads: usize, head_dim: usize, scale: f32,
            ) -> Result<()> {
                $algo(q, k, v, output, batch, seq_len, kv_len,
                      num_heads, num_kv_heads, head_dim, scale, $($extra,)? $dot)
            }
        }
    };
}

impl_cpu_attention!(CpuAttentionF16, naive_attention, dot_f16, None);
impl_cpu_attention!(CpuFlashAttention, flash_attention, dot_f32);
impl_cpu_attention!(CpuFlashAttentionF16, flash_attention, dot_f16);

#[cfg(feature = "cpu")]
impl Attention for CpuAttention {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }

    fn forward(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if seq_len == 1 && batch == 1 {
            par_attention_decode(
                q,
                k,
                v,
                output,
                0,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            );
            return Ok(());
        }
        naive_attention(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            None,
            dot_f32,
        )
    }

    fn forward_windowed(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        window_size: usize,
    ) -> Result<()> {
        if seq_len == 1 && batch == 1 {
            let kv_start = kv_len.saturating_sub(window_size);
            par_attention_decode(
                q,
                k,
                v,
                output,
                kv_start,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            );
            return Ok(());
        }
        naive_attention(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            Some(window_size),
            dot_f32,
        )
    }
}

/// The R1.5 Attention-trait SELECTOR over the par-prefill twin (SCAFFOLD
/// SIMD R1-②③ built the twin; R1.5 moved the engine's dispatch INTO the
/// trait impl; R4 re-armed the WINDOWED seq>1 body). The DELEGATION
/// SHAPE: the plain `forward`'s seq>1 body and the `forward_windowed`'s
/// seq>1 body run the STOCK `par_attention_prefill` (the env-bisected
/// twin — the armed ②③ lever arms resolve inside it, windowed rows
/// passing Some(window); TEMPURA_NO_PAR_PREFILL=1 keeps both on the
/// reference); EVERY other shape — decode (seq==1), the below-gate
/// prefill fallback, windowed decode, paged — DELEGATES to
/// `CpuAttention`'s existing bodies verbatim (no reimplementation; the
/// delegated arms are bit-identical to the reference by construction,
/// the armed twin arms are the REASSOCIATION-class banded twin — the
/// attention-TENSOR-level DualPipeline arm and the `VerifiedEquivalent`
/// row cite this type; a dot-level compare cannot express ③'s
/// per-output-element axpy accumulation). This is the construction-site
/// Attention impl the CPU pipeline serves (`KernelPipeline::cpu_verified`);
/// every later Attention impl (AVX-512 arms, NEON twins, the R5 hybrid
/// share) plugs into the same trait + comparator + registry pattern.
#[cfg(feature = "cpu")]
pub struct CpuAttentionPrefillTwin;

/// The R1.5 impl switch: TEMPURA_NO_PAR_PREFILL=1 keeps the selector on
/// `CpuAttention`'s reference bodies at every call (the R1-① bisect,
/// migrated from the engine call sites); unset or "0" = armed (the
/// kernels `env_flag` value convention). Cached in a OnceLock — the
/// bisect children prove the wiring in fresh processes.
#[cfg(feature = "cpu")]
pub fn par_prefill_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("TEMPURA_NO_PAR_PREFILL")
            .map(|v| v != "0")
            .unwrap_or(false)
    })
}

/// The selector's dispatch counter: one bump per seq>1 plain-attention
/// call routed to the twin, BEFORE the twin's internal pool gate (the
/// same point the engine call sites counted at, so the wiring children's
/// exact-delta semantics carry over unchanged). tp.rs's direct twin
/// calls do NOT pass through the selector and never bump it.
#[cfg(feature = "cpu")]
pub static PAR_PREFILL_DISPATCH_CALLS: AtomicU64 = AtomicU64::new(0);

/// The windowed twin of PAR_PREFILL_DISPATCH_CALLS (SCAFFOLD SIMD R4,
/// the gemma windowed re-arm): one bump per seq>1 WINDOWED attention call
/// routed to the twin's window path. Its own counter — the wiring
/// children must prove the windowed re-arm independently of the plain
/// arm (the delta is the re-arm's non-vacuity: 0 == bisected, one per
/// SWA layer == armed). seq==1 windowed decode and every delegated
/// shape never bump it.
#[cfg(feature = "cpu")]
pub static PAR_PREFILL_WINDOWED_DISPATCH_CALLS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "cpu")]
impl Attention for CpuAttentionPrefillTwin {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn forward(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if seq_len > 1 && par_prefill_enabled() {
            // The R1-① engine dispatch condition, verbatim: the twin
            // serves the seq>1 plain full-attention shape; its internal
            // gate keeps the below-pool shapes on naive_attention.
            PAR_PREFILL_DISPATCH_CALLS.fetch_add(1, Ordering::Relaxed);
            par_attention_prefill(
                q,
                k,
                v,
                output,
                batch,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                None,
            );
            return Ok(());
        }
        CpuAttention.forward(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
    }

    fn forward_windowed(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        window_size: usize,
    ) -> Result<()> {
        // SCAFFOLD SIMD R4 (the gemma windowed re-arm): the seq>1
        // windowed body routes through the twin's window path — the
        // same armed ②③ levers, the SAME window slicing
        // (`window_start` per query row) the forced body already
        // carries, pinned bit-exact vs naive_attention at the standing
        // window shapes (the R1-②③ gates). Class: the armed arms are
        // the ②③ REASSOCIATION band, identical to the plain arm;
        // the bisected arm delegates to CpuAttention's naive body —
        // bit-exact vs the pre-re-arm reference. seq==1 (windowed
        // decode) keeps the delegation: CpuAttention's m=1 arm runs
        // the parallel decode kernel with the windowed kv_start.
        if seq_len > 1 && par_prefill_enabled() {
            PAR_PREFILL_WINDOWED_DISPATCH_CALLS.fetch_add(1, Ordering::Relaxed);
            par_attention_prefill(
                q,
                k,
                v,
                output,
                batch,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                Some(window_size),
            );
            return Ok(());
        }
        CpuAttention.forward_windowed(
            q,
            k,
            v,
            output,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            window_size,
        )
    }

    fn forward_paged(
        &self,
        q: &[f32],
        k_pages: &[f32],
        v_pages: &[f32],
        output: &mut [f32],
        block_table: &[u32],
        num_blocks: usize,
        block_size: usize,
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        // Delegation, NOT the trait default: the default would gather the
        // pages and re-enter THIS forward (arming the twin on gathered
        // paged shapes); CpuAttention's own default gathers and runs its
        // reference body — the pre-R1.5 paged class, preserved exactly.
        CpuAttention.forward_paged(
            q,
            k_pages,
            v_pages,
            output,
            block_table,
            num_blocks,
            block_size,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
    }
}

/// BANDED (never 0.0): the ②③ SIMD arms reassociate the QK dot's
/// lane-accumulated fold (measured <= 1 ulp vs ggml's own compiled fold,
/// crossval:ggml_crossval_dot_f32_arch) and fuse the V axpy's
/// multiply-add (per-element order preserved). The bound is the standing
/// reassociation band (1e-4 rel-to-max); the evidence rows are the
/// kernel-verify tensor-level compare, the kernels per-lever banded test,
/// and the C-vector oracle consumers.
#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuAttention> for CpuAttentionPrefillTwin {
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "kernel-verify:attention_ref_vs_prefill_twin + \
         test:attention::tests::test_par_attention_prefill_levers_banded_vs_scalar + \
         crossval:ggml_crossval_dot_f32_arch"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
pub struct CudaAttention {
    gpu: crate::gpu::GpuContext,
    module: crate::gpu::attention_kernel::kernels::LoadedModule,
    flash_module: Option<crate::gpu::flash_attention_kernel::kernels::LoadedModule>,
    decode_module: Option<crate::gpu::flash_decode_kernel::kernels::LoadedModule>,
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Send for CudaAttention {}
#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Sync for CudaAttention {}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaAttention {
    pub fn gpu(&self) -> &crate::gpu::GpuContext {
        &self.gpu
    }

    pub fn new() -> Result<Self> {
        let gpu = crate::gpu::GpuContext::new(0)?;
        let module = crate::gpu::attention_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        let flash_module = crate::gpu::flash_attention_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))
            .ok();
        let decode_module = crate::gpu::flash_decode_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))
            .ok();
        Ok(Self {
            gpu,
            module,
            flash_module,
            decode_module,
        })
    }

    pub fn with_context(ctx: std::sync::Arc<cuda_core::CudaContext>) -> Result<Self> {
        let gpu = crate::gpu::GpuContext::from_context(ctx);
        let module = crate::gpu::attention_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        let flash_module = crate::gpu::flash_attention_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))
            .ok();
        let decode_module = crate::gpu::flash_decode_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))
            .ok();
        Ok(Self {
            gpu,
            module,
            flash_module,
            decode_module,
        })
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
#[allow(clippy::too_many_arguments)]
impl CudaAttention {
    pub fn forward_device(
        &self,
        q: &DeviceBuffer<f32>,
        k: &DeviceBuffer<f32>,
        v: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();

        if head_dim == 128 && seq_len == 1 {
            if kv_len >= 512 {
                if let Some(ref decode) = self.decode_module {
                    let kv_per_split = 256usize;
                    let num_splits = kv_len.div_ceil(kv_per_split);
                    let partials_size = batch * num_heads * num_splits * (head_dim + 2);
                    let mut partials = crate::gpu::alloc_device(&stream, partials_size)?;

                    let partial_config = LaunchConfig {
                        grid_dim: (num_heads as u32, num_splits as u32, batch as u32),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    decode
                        .flash_decode_partial(
                            &stream,
                            partial_config,
                            q,
                            k,
                            v,
                            &mut partials,
                            batch as u32,
                            kv_len as u32,
                            num_heads as u32,
                            num_kv_heads as u32,
                            head_dim as u32,
                            num_splits as u32,
                            kv_per_split as u32,
                            scale,
                        )
                        .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

                    let reduce_config = LaunchConfig {
                        grid_dim: (num_heads as u32, 1, batch as u32),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    decode
                        .flash_decode_reduce(
                            &stream,
                            reduce_config,
                            &partials,
                            output,
                            batch as u32,
                            num_heads as u32,
                            head_dim as u32,
                            num_splits as u32,
                        )
                        .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

                    return Ok(());
                }
            }

            if let Some(ref flash) = self.flash_module {
                let config = LaunchConfig {
                    grid_dim: (
                        num_heads as u32,
                        (seq_len as u32).div_ceil(32),
                        batch as u32,
                    ),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                };
                flash
                    .flash_attention_forward(
                        &stream,
                        config,
                        q,
                        k,
                        v,
                        output,
                        batch as u32,
                        seq_len as u32,
                        kv_len as u32,
                        num_heads as u32,
                        num_kv_heads as u32,
                        head_dim as u32,
                        scale,
                    )
                    .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
                return Ok(());
            }
        }

        let total = batch * seq_len * num_heads * head_dim;
        self.module
            .attention_forward(
                &stream,
                LaunchConfig::for_num_elems(total as u32),
                q,
                k,
                v,
                output,
                batch as u32,
                seq_len as u32,
                kv_len as u32,
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                scale,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn forward_device_with_mode(
        &self,
        q: &DeviceBuffer<f32>,
        k: &DeviceBuffer<f32>,
        v: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        mode: crate::AttentionMode,
    ) -> crate::Result<()> {
        use crate::AttentionMode::*;
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();

        match mode {
            NaiveF32 => {
                let total = batch * seq_len * num_heads * head_dim;
                self.module
                    .attention_forward(
                        &stream,
                        LaunchConfig::for_num_elems(total as u32),
                        q,
                        k,
                        v,
                        output,
                        batch as u32,
                        seq_len as u32,
                        kv_len as u32,
                        num_heads as u32,
                        num_kv_heads as u32,
                        head_dim as u32,
                        scale,
                    )
                    .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
            }
            NaiveF16 => {
                let total = batch * seq_len * num_heads * head_dim;
                self.module
                    .attention_forward_f16(
                        &stream,
                        LaunchConfig::for_num_elems(total as u32),
                        q,
                        k,
                        v,
                        output,
                        batch as u32,
                        seq_len as u32,
                        kv_len as u32,
                        num_heads as u32,
                        num_kv_heads as u32,
                        head_dim as u32,
                        scale,
                    )
                    .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
            }
            FlashF16 => {
                let flash = self.flash_module.as_ref().ok_or_else(|| {
                    crate::KernelError::InvalidConfig("flash module not loaded".into())
                })?;
                let config = LaunchConfig {
                    grid_dim: (
                        num_heads as u32,
                        (seq_len as u32).div_ceil(32),
                        batch as u32,
                    ),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                };
                flash
                    .flash_attention_forward(
                        &stream,
                        config,
                        q,
                        k,
                        v,
                        output,
                        batch as u32,
                        seq_len as u32,
                        kv_len as u32,
                        num_heads as u32,
                        num_kv_heads as u32,
                        head_dim as u32,
                        scale,
                    )
                    .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
            }
            FlashF32 => {
                let flash = self.flash_module.as_ref().ok_or_else(|| {
                    crate::KernelError::InvalidConfig("flash module not loaded".into())
                })?;
                let total = batch * seq_len * num_heads;
                let config = LaunchConfig::for_num_elems(total as u32);
                flash
                    .flash_attention_forward_f32(
                        &stream,
                        config,
                        q,
                        k,
                        v,
                        output,
                        batch as u32,
                        seq_len as u32,
                        kv_len as u32,
                        num_heads as u32,
                        num_kv_heads as u32,
                        head_dim as u32,
                        scale,
                    )
                    .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
            }
            Auto => {
                return self.forward_device(
                    q,
                    k,
                    v,
                    output,
                    batch,
                    seq_len,
                    kv_len,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                );
            }
        }
        Ok(())
    }

    pub fn forward_device_naive(
        &self,
        q: &DeviceBuffer<f32>,
        k: &DeviceBuffer<f32>,
        v: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let total = batch * seq_len * num_heads * head_dim;
        self.module
            .attention_forward(
                &stream,
                LaunchConfig::for_num_elems(total as u32),
                q,
                k,
                v,
                output,
                batch as u32,
                seq_len as u32,
                kv_len as u32,
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                scale,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn forward_device_f16kv(
        &self,
        q: &DeviceBuffer<f32>,
        k: &DeviceBuffer<u16>,
        v: &DeviceBuffer<u16>,
        output: &mut DeviceBuffer<f32>,
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();

        if head_dim == 128 && seq_len > 0 {
            if let Some(ref flash) = self.flash_module {
                let config = LaunchConfig {
                    grid_dim: (
                        num_heads as u32,
                        (seq_len as u32).div_ceil(32),
                        batch as u32,
                    ),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                };
                flash
                    .flash_attention_forward_f16(
                        &stream,
                        config,
                        q,
                        k,
                        v,
                        output,
                        batch as u32,
                        seq_len as u32,
                        kv_len as u32,
                        num_heads as u32,
                        num_kv_heads as u32,
                        head_dim as u32,
                        scale,
                    )
                    .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
                return Ok(());
            }
        }

        Err(crate::KernelError::InvalidConfig(
            "FP16 KV attention requires head_dim=128 and flash module".to_string(),
        ))
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl Attention for CudaAttention {
    fn forward(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let total = batch * seq_len * num_heads * head_dim;

        let q_dev = crate::gpu::to_device(&stream, q)?;
        let k_dev = crate::gpu::to_device(&stream, k)?;
        let v_dev = crate::gpu::to_device(&stream, v)?;
        let mut out_dev = crate::gpu::to_device(&stream, &vec![0.0f32; total])?;

        self.forward_device(
            &q_dev,
            &k_dev,
            &v_dev,
            &mut out_dev,
            batch,
            seq_len,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )?;

        crate::gpu::copy_back(&stream, &out_dev, output)?;
        Ok(())
    }
}

#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn attention_q_offset_in_bounds() {
        let batch: usize = kani::any();
        let seq_len: usize = kani::any();
        let num_heads: usize = kani::any();
        let head_dim: usize = kani::any();

        kani::assume(batch >= 1 && batch <= 2);
        kani::assume(seq_len >= 1 && seq_len <= 4);
        kani::assume(num_heads >= 1 && num_heads <= 4);
        kani::assume(head_dim >= 1 && head_dim <= 4);

        let q_len = batch * seq_len * num_heads * head_dim;

        let b: usize = kani::any();
        let s: usize = kani::any();
        let h: usize = kani::any();
        kani::assume(b < batch);
        kani::assume(s < seq_len);
        kani::assume(h < num_heads);

        let q_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
        assert!(q_offset + head_dim <= q_len);
    }

    #[kani::proof]
    fn attention_kv_offset_in_bounds() {
        let batch: usize = kani::any();
        let kv_len: usize = kani::any();
        let num_kv_heads: usize = kani::any();
        let head_dim: usize = kani::any();

        kani::assume(batch >= 1 && batch <= 2);
        kani::assume(kv_len >= 1 && kv_len <= 4);
        kani::assume(num_kv_heads >= 1 && num_kv_heads <= 4);
        kani::assume(head_dim >= 1 && head_dim <= 4);

        let k_len = batch * kv_len * num_kv_heads * head_dim;

        let b: usize = kani::any();
        let kv_s: usize = kani::any();
        let kv_h: usize = kani::any();
        kani::assume(b < batch);
        kani::assume(kv_s < kv_len);
        kani::assume(kv_h < num_kv_heads);

        let k_offset = ((b * kv_len + kv_s) * num_kv_heads + kv_h) * head_dim;
        assert!(k_offset + head_dim <= k_len);
    }

    #[kani::proof]
    fn attention_batch_isolation_no_overlap() {
        let batch: usize = kani::any();
        let seq_len: usize = kani::any();
        let num_heads: usize = kani::any();
        let head_dim: usize = kani::any();

        kani::assume(batch >= 2 && batch <= 4);
        kani::assume(seq_len >= 1 && seq_len <= 2);
        kani::assume(num_heads >= 1 && num_heads <= 2);
        kani::assume(head_dim >= 1 && head_dim <= 4);

        let b1: usize = kani::any();
        let b2: usize = kani::any();
        kani::assume(b1 < batch);
        kani::assume(b2 < batch);
        kani::assume(b1 != b2);

        let stride = seq_len * num_heads * head_dim;
        let start1 = b1 * stride;
        let end1 = start1 + stride;
        let start2 = b2 * stride;
        let end2 = start2 + stride;

        assert!(end1 <= start2 || end2 <= start1);
    }

    /// SCAFFOLD SIMD R4 (the gemma windowed re-arm): the window slicing
    /// every windowed prefill row computes — `window_start` never
    /// underflows (the `causal_limit >= w` guard), never exceeds
    /// `causal_limit`, and every UNMASKED kv row index stays inside the
    /// cache (`kv_s <= causal_limit < kv_len`). The same match body
    /// serves naive_attention and par_attention_prefill_forced; the
    /// armed twin's window path (the R4 selector arm) reuses it verbatim.
    /// Pure integer, concrete dims (the round-9 pattern).
    #[kani::proof]
    fn attention_window_mask_in_bounds() {
        let seq_len: usize = kani::any();
        let kv_len: usize = kani::any();
        let w: usize = kani::any();
        kani::assume(seq_len >= 1 && seq_len <= 8);
        kani::assume(kv_len >= seq_len && kv_len <= 16);
        kani::assume(w >= 1 && w <= 32);

        let s: usize = kani::any();
        kani::assume(s < seq_len);

        let cache_offset = kv_len - seq_len;
        let causal_limit = cache_offset + s;
        assert!(causal_limit < kv_len);

        let window_start = match Some(w) {
            Some(w) if causal_limit >= w => causal_limit - w + 1,
            _ => 0,
        };
        assert!(window_start <= causal_limit);

        // Every unmasked row: window_start <= kv_s <= causal_limit.
        let kv_s: usize = kani::any();
        kani::assume(kv_s >= window_start);
        kani::assume(kv_s <= causal_limit);
        assert!(kv_s < kv_len);
    }

    #[kani::proof]
    fn paged_decode_kv_start_mask_in_bounds() {
        // SCAFFOLD SIMD m=1 windowed-decode close (2026-12-22c): the paged
        // decode twin's kv_start mask. Pure integer, concrete dims (the
        // symbolic-length lesson). The masked branch writes scores[kv_s]
        // without touching the pool; every UNMASKED kv_s reaches the
        // paged_row_offset address chain in-bounds, and the block-table
        // index stays below the table length for every kv_s < kv_len.
        const BLOCK_SIZE: usize = 4;
        const NUM_BLOCKS: usize = 3;
        const N_KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 4;
        const KV_LEN: usize = NUM_BLOCKS * BLOCK_SIZE - 3; // 9 (a partial tail block)
        const NUM_POOL_PAGES: usize = 5;

        let kv_start: usize = kani::any();
        kani::assume(kv_start <= KV_LEN);

        let stride = N_KV_HEADS * HEAD_DIM;
        let kv_h: usize = kani::any();
        kani::assume(kv_h < N_KV_HEADS);

        let block_table: [u32; NUM_BLOCKS] = kani::any();
        for b in block_table {
            kani::assume((b as usize) < NUM_POOL_PAGES);
        }

        let kv_s: usize = kani::any();
        kani::assume(kv_s < KV_LEN);
        // The mask branch: no pool dereference at all below kv_start.
        if kv_s < kv_start {
            assert!(kv_s < KV_LEN); // scores[kv_s] write in bounds
        } else {
            // The address chain the unmasked branch dereferences.
            let block = block_table[kv_s / BLOCK_SIZE] as usize;
            assert!(block < NUM_POOL_PAGES);
            let page_row = block * BLOCK_SIZE + kv_s % BLOCK_SIZE;
            let offset = (page_row * N_KV_HEADS + kv_h) * HEAD_DIM;
            assert!(offset + HEAD_DIM <= NUM_POOL_PAGES * BLOCK_SIZE * stride);
        }
    }

    /// The f32 PAGED twin's SWA window mask (the R4b surfaced item's
    /// close): the same `window_start` match body the contiguous
    /// references carry, plus the tile-level skip. Pure integer,
    /// concrete dims (the round-9 pattern); the shard mirrors
    /// `attention_window_mask_in_bounds` for the flash-order body:
    /// `window_start` never underflows and never exceeds
    /// `causal_limit`; a tile fully below `window_start` takes the
    /// skip branch (NO pool dereference, no tile buffer); inside a
    /// live tile the masked branch writes only `scores[kv_s]`, and
    /// every UNMASKED kv_s satisfies `kv_s < kv_len` (the pool-envelope
    /// precondition the entry asserts derive).
    #[kani::proof]
    fn paged_flash_window_mask_in_bounds() {
        const FLASH_BC: usize = 32;
        const KV_LEN: usize = 37; // ragged vs FLASH_BC (the test shape)
        const SEQ_LEN: usize = 5;

        let s: usize = kani::any();
        kani::assume(s < SEQ_LEN);
        let w: usize = kani::any();
        kani::assume(w >= 1 && w <= 64);

        let cache_offset = KV_LEN - SEQ_LEN;
        let causal_limit = cache_offset + s;
        assert!(causal_limit < KV_LEN);

        let window_start = match Some(w) {
            Some(w) if causal_limit >= w => causal_limit - w + 1,
            _ => 0,
        };
        assert!(window_start <= causal_limit);

        let tile: usize = kani::any();
        kani::assume(tile < KV_LEN.div_ceil(FLASH_BC));
        let tile_start = tile * FLASH_BC;
        let tile_end = (tile_start + FLASH_BC).min(KV_LEN);
        if window_start >= tile_end {
            // the skip branch: nothing is touched
        } else {
            let kv_s: usize = kani::any();
            kani::assume(kv_s >= tile_start && kv_s < tile_end);
            if kv_s > causal_limit || kv_s < window_start {
                // masked: scores[kv_s] write only
                assert!(kv_s < KV_LEN);
            } else {
                // live: reaches the paged_row_offset address chain
                assert!(window_start <= kv_s && kv_s <= causal_limit);
                assert!(kv_s < KV_LEN);
            }
        }
    }

    #[kani::proof]
    fn paged_row_offset_in_bounds() {
        // The tile->page->offset arithmetic of the paged attention
        // reference (and the cutile gather's sparse index chain).  Concrete
        // dims (per the symbolic-length lesson); symbolic token and table
        // entries exercise the full div/mod/page chain.
        const BLOCK_SIZE: usize = 4;
        const NUM_BLOCKS: usize = 3;
        const N_KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 4;
        const NUM_POOL_PAGES: usize = 5;

        let stride = N_KV_HEADS * HEAD_DIM;
        let pool_len = NUM_POOL_PAGES * BLOCK_SIZE * stride;

        let mut block_table = [0u32; NUM_BLOCKS];
        for i in 0..NUM_BLOCKS {
            let page: u32 = kani::any();
            kani::assume((page as usize) < NUM_POOL_PAGES);
            block_table[i] = page;
        }

        let token: usize = kani::any();
        kani::assume(token < NUM_BLOCKS * BLOCK_SIZE);
        let kv_h: usize = kani::any();
        kani::assume(kv_h < N_KV_HEADS);

        let off = super::paged_row_offset(&block_table, BLOCK_SIZE, stride, token, kv_h, HEAD_DIM);
        assert!(off + HEAD_DIM <= pool_len);
    }

    #[kani::proof]
    fn paged_row_offset_identity_table() {
        // With an identity block table the paged offset collapses to the
        // contiguous-cache offset -- the arithmetic core of the
        // identity-table equivalence between paged and flash attention.
        const BLOCK_SIZE: usize = 4;
        const NUM_BLOCKS: usize = 3;
        const N_KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 4;

        let stride = N_KV_HEADS * HEAD_DIM;
        let block_table = [0u32, 1, 2];

        let token: usize = kani::any();
        kani::assume(token < NUM_BLOCKS * BLOCK_SIZE);
        let kv_h: usize = kani::any();
        kani::assume(kv_h < N_KV_HEADS);

        let off = super::paged_row_offset(&block_table, BLOCK_SIZE, stride, token, kv_h, HEAD_DIM);
        assert!(off == token * stride + kv_h * HEAD_DIM);
    }

    #[kani::proof]
    fn paged_row_offset_affine_one_page_per_tile() {
        // The GPU kernel's block_size == BC specialization (see
        // cutile_flash_attn_heads_paged): with one page per tile the pool
        // row is the AFFINE chain (page * BC + i) * stride + kv_h * hd,
        // and it must agree with the general divi/remi chain for
        // token = page * BC + i.
        const BLOCK_SIZE: usize = 4;
        const N_KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 4;
        const NUM_BLOCKS: usize = 3;

        let stride = N_KV_HEADS * HEAD_DIM;
        let page: usize = kani::any();
        let i: usize = kani::any();
        let kv_h: usize = kani::any();
        kani::assume(page < NUM_BLOCKS);
        kani::assume(i < BLOCK_SIZE);
        kani::assume(kv_h < N_KV_HEADS);

        // Every table entry maps to `page` (the gather view's scalar load).
        let block_table = [page as u32; NUM_BLOCKS];
        let token = page * BLOCK_SIZE + i;
        kani::assume(token < NUM_BLOCKS * BLOCK_SIZE);

        let general =
            super::paged_row_offset(&block_table, BLOCK_SIZE, stride, token, kv_h, HEAD_DIM);
        let affine = (page * BLOCK_SIZE + i) * stride + kv_h * HEAD_DIM;
        assert!(general == affine);
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn alibi_slopes_no_panic() {
        let n_heads: usize = kani::any();
        kani::assume(n_heads >= 1 && n_heads <= 8);
        let max_bias: f32 = kani::any();
        kani::assume(max_bias.is_finite() && max_bias >= 0.0 && max_bias <= 16.0);
        let slopes = super::alibi_slopes(n_heads, max_bias);
        assert!(slopes.len() == n_heads);
    }

    // alibi_slopes_positive / alibi_slopes_decreasing were Kani harnesses
    // until 2026-11-05: alibi_slopes computes powf chains, and CBMC
    // bit-blasts float transcendentals -- the harnesses needed 20+ GB and
    // never completed. Float-transcendental properties run as the unit test
    // below instead (repo convention: proptest/tests for f32 transcendental
    // properties, Kani for integer/bit/indexing properties).

    #[kani::proof]
    fn gpu_attention_thread_decomposition_in_bounds() {
        let batch: usize = kani::any();
        let seq_len: usize = kani::any();
        let num_heads: usize = kani::any();
        let head_dim: usize = kani::any();

        kani::assume(batch >= 1 && batch <= 2);
        kani::assume(seq_len >= 1 && seq_len <= 2);
        kani::assume(num_heads >= 1 && num_heads <= 2);
        kani::assume(head_dim >= 1 && head_dim <= 4);

        let total = batch * seq_len * num_heads * head_dim;
        let q_len = total;

        let i: usize = kani::any();
        kani::assume(i < total);

        let hd = head_dim;
        let nh = num_heads;
        let sl = seq_len;

        let d = i % hd;
        let h = (i / hd) % nh;
        let s = (i / hd / nh) % sl;
        let b = i / hd / nh / sl;

        assert!(b < batch);
        assert!(s < seq_len);
        assert!(h < num_heads);
        assert!(d < head_dim);

        let q_base = ((b * sl + s) * nh + h) * hd;
        assert!(q_base + d < q_len);
    }

    /// Paged decode (branch pd-paged-decode): the decode twin's gather loop
    /// resolves one row per kv_s < kv_len through the block table — for
    /// EVERY kv_s and kv_h with valid table entries, the row offset stays
    /// in the pool. Concrete dims (per the symbolic-length lesson; the
    /// companion `paged_row_offset_in_bounds` covers other dim tuples),
    /// symbolic token/head/table entries exercise the full loop range.
    #[kani::proof]
    fn paged_decode_row_offset_in_bounds() {
        const KV_LEN: usize = 10;
        const NUM_BLOCKS: usize = 3;
        const NUM_KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 4;
        const BLOCK_SIZE: usize = 4;
        const TOTAL_PAGES: usize = 5;

        let stride = NUM_KV_HEADS * HEAD_DIM;
        let pool_len = TOTAL_PAGES * BLOCK_SIZE * stride;

        let mut table = [0u32; NUM_BLOCKS];
        for i in 0..NUM_BLOCKS {
            let p: u32 = kani::any();
            kani::assume((p as usize) < TOTAL_PAGES);
            table[i] = p;
        }

        // the twin's loop: every kv_s in 0..KV_LEN, every kv_h
        let kv_s: usize = kani::any();
        let kv_h: usize = kani::any();
        kani::assume(kv_s < KV_LEN);
        kani::assume(kv_h < NUM_KV_HEADS);

        let off = super::paged_row_offset(&table, BLOCK_SIZE, stride, kv_s, kv_h, HEAD_DIM);
        assert!(off + HEAD_DIM <= pool_len);
    }

    #[kani::proof]
    fn attention_prefill_v_interchange_address() {
        // SCAFFOLD SIMD R1-③: the loop-interchange core of the V rewrite.
        // For EVERY (kv_s, d) the d-major strided read address equals the
        // kv-major contiguous slice's element address -- the rewrite
        // reads EXACTLY the same elements (the ascending-kv ORDER
        // preservation per accumulator is the bit-exact unit pin; this
        // shard carries the integer/address half).
        const BATCH: usize = 2;
        const KV_LEN: usize = 4;
        const NUM_KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 4;

        let v_len = BATCH * KV_LEN * NUM_KV_HEADS * HEAD_DIM;

        let b: usize = kani::any();
        let kv_s: usize = kani::any();
        let kv_h: usize = kani::any();
        let d: usize = kani::any();
        kani::assume(b < BATCH);
        kani::assume(kv_s < KV_LEN);
        kani::assume(kv_h < NUM_KV_HEADS);
        kani::assume(d < HEAD_DIM);

        // the ORIGINAL d-major body: v_offset = row_base + d
        let dmajor = ((b * KV_LEN + kv_s) * NUM_KV_HEADS + kv_h) * HEAD_DIM + d;
        // the REWRITTEN kv-major body: the row slice base, element d
        let row_base = ((b * KV_LEN + kv_s) * NUM_KV_HEADS + kv_h) * HEAD_DIM;
        let kvmajor = row_base + d;

        assert!(dmajor == kvmajor);
        assert!(row_base + HEAD_DIM <= v_len);
    }
}

#[cfg(feature = "cuda")]
pub type CudaAttention = crate::cutile_flash_attention::CutileFlashAttention;

#[cfg(feature = "cuda")]
impl crate::VerifiedEquivalent<CpuAttention> for CudaAttention {
    fn max_relative_error() -> f64 {
        0.01
    }
    fn proof_name() -> &'static str {
        "verus:gpu_kernels::lemma_cutile_attention_bounded_error"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuAttention> for CpuFlashAttention {
    fn max_relative_error() -> f64 {
        0.0001
    }
    fn proof_name() -> &'static str {
        "verus:cpu_attention_variants::lemma_flash_attention_output_identity"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuAttention> for CpuAttentionF16 {
    fn max_relative_error() -> f64 {
        0.001
    }
    fn proof_name() -> &'static str {
        "verus:cpu_attention_variants::lemma_f16_attention_bounded_error"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuAttention> for CpuAttentionGgml {
    fn max_relative_error() -> f64 {
        0.0001
    }
    fn proof_name() -> &'static str {
        "verus:cpu_attention_variants::lemma_ggml_attention_bounded_error"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuAttention> for CpuPagedAttention {
    /// Bitwise-identical to the contiguous flash reference when the pool
    /// holds the same values (identity AND shuffled page mappings) --
    /// test_paged_attention_identity_and_shuffled_match_flash.  The bound
    /// cites the Kani/Verus coverage of the offset arithmetic, not a
    /// numerical tolerance.
    fn max_relative_error() -> f64 {
        0.0
    }
    fn proof_name() -> &'static str {
        "verus:paged_attention::lemma_paged_offset_in_bounds"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_attention_decode_paged_bitexact_vs_contiguous() {
        // The paged decode twin must be BITWISE-identical to the contiguous
        // decode kernel on the same values — identity AND shuffled page
        // maps (identity tables cannot catch index-mapping bugs). This is
        // the bit-exactness contract the paged-resident PD decode path
        // relies on (branch pd-paged-decode).
        let (num_heads, num_kv_heads, head_dim) = (4usize, 2usize, 8usize);
        let scale = 1.0 / (head_dim as f32).sqrt();

        for &(kv_len, block_size) in &[
            (37usize, 8usize),
            (64usize, 16usize),
            (33usize, 4usize),
            (5usize, 4usize),
        ] {
            let stride = num_kv_heads * head_dim;
            let mut s = 0x9E37_79B9u32;
            let mut nxt = || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5
            };
            let q: Vec<f32> = (0..num_heads * head_dim).map(|_| nxt()).collect();
            let k: Vec<f32> = (0..kv_len * stride).map(|_| nxt()).collect();
            let v: Vec<f32> = (0..kv_len * stride).map(|_| nxt()).collect();

            let mut contig = vec![0.0f32; num_heads * head_dim];
            par_attention_decode(
                &q,
                &k,
                &v,
                &mut contig,
                0,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            );

            let num_blocks = kv_len.div_ceil(block_size);
            let pool_rows = num_blocks * block_size;
            let scatter = |contig: &[f32], table: &[u32]| -> Vec<f32> {
                let mut pool = vec![0.0f32; pool_rows * stride];
                for tok in 0..kv_len {
                    let page = table[tok / block_size] as usize;
                    let dst = (page * block_size + tok % block_size) * stride;
                    pool[dst..dst + stride]
                        .copy_from_slice(&contig[tok * stride..(tok + 1) * stride]);
                }
                pool
            };

            // kv_start arms: 0 = the standing full-cache class, and a
            // BINDING window (the m=1 SWA close — kv_start>0 must match the
            // contiguous windowed call bit-for-bit; window >= kv_len must
            // collapse to the full-cache bits).
            for kv_start in [
                0usize,
                kv_len / 3,
                kv_len.saturating_sub(2),
                kv_len.saturating_sub(1),
            ] {
                let mut contig_w = vec![0.0f32; num_heads * head_dim];
                par_attention_decode(
                    &q,
                    &k,
                    &v,
                    &mut contig_w,
                    kv_start,
                    kv_len,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                );
                if kv_start == 0 {
                    for (i, (a, b)) in contig_w.iter().zip(&contig).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "kv_start=0 elem {i}");
                    }
                }

                for table in [
                    (0..num_blocks as u32).collect::<Vec<u32>>(),
                    (0..num_blocks)
                        .map(|i| ((i + 1) % num_blocks) as u32)
                        .collect::<Vec<u32>>(),
                ] {
                    let mut paged = vec![0.0f32; num_heads * head_dim];
                    par_attention_decode_paged(
                        &q,
                        &scatter(&k, &table),
                        &scatter(&v, &table),
                        &table,
                        block_size,
                        &mut paged,
                        kv_start,
                        kv_len,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        scale,
                    );
                    for (i, (a, b)) in paged.iter().zip(&contig_w).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "kv={kv_len} bs={block_size} kv_start={kv_start} table={table:?} elem {i}: {a} vs {b}"
                        );
                    }
                }
            }

            for table in [
                (0..num_blocks as u32).collect::<Vec<u32>>(),
                (0..num_blocks)
                    .map(|i| ((i + 1) % num_blocks) as u32)
                    .collect::<Vec<u32>>(),
            ] {
                let mut paged = vec![0.0f32; num_heads * head_dim];
                par_attention_decode_paged(
                    &q,
                    &scatter(&k, &table),
                    &scatter(&v, &table),
                    &table,
                    block_size,
                    &mut paged,
                    0,
                    kv_len,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                );
                for (i, (a, b)) in paged.iter().zip(&contig).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "kv={kv_len} bs={block_size} table={table:?} elem {i}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_par_attention_prefill_bitexact_vs_naive() {
        // The parallel prefill twin must be BITWISE-identical to the
        // scalar reference (`naive_attention`) on the exact shapes the
        // R1 wiring serves: the fallback's seq>1 plain-attention rows
        // over the contiguous cache. Shapes cover the dense-8B serving
        // class (32q/8kv/128hd) with a kv carry, a fresh prefill chunk,
        // the tiny-test engine class, and the windowed variant the TP
        // side routes. kv_len >= 64 in every arm so the twin's internal
        // naive fallback never engages (non-vacuous comparison).
        //
        // SCAFFOLD SIMD R1-②③: the SCALAR lever arms are forced here
        // (both levers bisected) — the bit-identity pin for the reference
        // class, including ③'s kv-major-scalar loop-interchange vs the
        // original d-major body inside `naive_attention`. The ARMED
        // (SIMD) arms are a reassociation class: banded in
        // `test_par_attention_prefill_levers_banded_vs_scalar` below, and
        // the ENV wiring is proven by the child pair
        // `par_prefill_lever_bisect_*` (the OnceLock caches the env, so
        // cross-arm proof needs a second process).
        let shapes: &[(usize, usize, usize, usize, usize, Option<usize>)] = &[
            (32, 8, 128, 512, 256, None),
            (32, 8, 128, 130, 0, None),
            (32, 8, 128, 512, 256, Some(128)),
            (4, 4, 16, 128, 0, None),
        ];
        for &(nh, nkv, hd, seq, carry, window) in shapes {
            let kv_len = seq + carry;
            assert!(kv_len >= 64, "twin's internal fallback must not engage");
            let scale = 1.0 / (hd as f32).sqrt();
            let mut s = 0x2545_F491u32;
            let mut nxt = || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5
            };
            let q: Vec<f32> = (0..seq * nh * hd).map(|_| nxt()).collect();
            let k: Vec<f32> = (0..kv_len * nkv * hd).map(|_| nxt()).collect();
            let v: Vec<f32> = (0..kv_len * nkv * hd).map(|_| nxt()).collect();

            let mut ref_out = vec![0.0f32; seq * nh * hd];
            naive_attention(
                &q,
                &k,
                &v,
                &mut ref_out,
                1,
                seq,
                kv_len,
                nh,
                nkv,
                hd,
                scale,
                window,
                dot_f32,
            )
            .ok();
            let mut par_out = vec![0.0f32; seq * nh * hd];
            par_attention_prefill_forced(
                PrefillDotArm::ScalarSeq,
                PrefillVArm::KvMajorScalar,
                None,
                &q,
                &k,
                &v,
                &mut par_out,
                1,
                seq,
                kv_len,
                nh,
                nkv,
                hd,
                scale,
                window,
            );
            for (i, (a, b)) in par_out.iter().zip(&ref_out).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "nh={nh} nkv={nkv} hd={hd} seq={seq} carry={carry} win={window:?} elem {i}"
                );
            }
        }
    }

    #[test]
    fn test_par_attention_prefill_levers_banded_vs_scalar() {
        // The ②③ SIMD arms are a REASSOCIATION class change vs the scalar
        // reference: banded, never bit-exact. Per-lever attribution (dot
        // alone, V alone, composed) against the all-scalar arm, plus the
        // value discriminator (each lever must differ SOMEWHERE on a SIMD
        // host — near-cancelling folds round identically on many
        // elements, so the whole-tensor signature is the honest
        // non-vacuity proof). On hosts without the probed SIMD class the
        // armed arms collapse to scalar and the band asserts degrade to
        // bit-exact (still a live test of the fallback wiring).
        let simd_class = prefill_simd_class();
        eprintln!("prefill lever test on simd_class={simd_class:?}");
        let shapes: &[(usize, usize, usize, usize, usize, Option<usize>)] = &[
            (32, 8, 128, 130, 0, None),
            (32, 8, 128, 512, 256, Some(128)),
        ];
        for &(nh, nkv, hd, seq, carry, window) in shapes {
            let kv_len = seq + carry;
            let scale = 1.0 / (hd as f32).sqrt();
            let mut s = 0x5EED_0001u32;
            let mut nxt = || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5
            };
            let q: Vec<f32> = (0..seq * nh * hd).map(|_| nxt()).collect();
            let k: Vec<f32> = (0..kv_len * nkv * hd).map(|_| nxt()).collect();
            let v: Vec<f32> = (0..kv_len * nkv * hd).map(|_| nxt()).collect();

            let mut scalar_out = vec![0.0f32; seq * nh * hd];
            par_attention_prefill_forced(
                PrefillDotArm::ScalarSeq,
                PrefillVArm::KvMajorScalar,
                None,
                &q,
                &k,
                &v,
                &mut scalar_out,
                1,
                seq,
                kv_len,
                nh,
                nkv,
                hd,
                scale,
                window,
            );

            let mut max_ref = 0.0f32;
            for &x in &scalar_out {
                max_ref = max_ref.max(x.abs());
            }

            let arms = [
                ("dot-only", PrefillDotArm::Simd, PrefillVArm::KvMajorScalar),
                ("v-only", PrefillDotArm::ScalarSeq, PrefillVArm::KvMajorSimd),
                ("composed", PrefillDotArm::Simd, PrefillVArm::KvMajorSimd),
            ];
            let mut any_diff = vec![false; arms.len()];
            for (ai, (tag, dot_arm, v_arm)) in arms.iter().enumerate() {
                let mut out = vec![0.0f32; seq * nh * hd];
                par_attention_prefill_forced(
                    *dot_arm, *v_arm, simd_class, &q, &k, &v, &mut out, 1, seq, kv_len, nh, nkv,
                    hd, scale, window,
                );
                let mut max_abs = 0.0f32;
                for (_i, (a, b)) in out.iter().zip(&scalar_out).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        any_diff[ai] = true;
                    }
                    max_abs = max_abs.max((a - b).abs());
                }
                let rel = max_abs / max_ref.max(1e-30);
                eprintln!("{tag}: nh={nh} seq={seq} max_abs={max_abs:.3e} rel-to-max={rel:.3e}");
                // BAND (reassociation class): the C-vector oracle measures
                // the dot arms at <= 1 ulp; through softmax the shift is
                // far below this gate. rel-to-max-reference discipline
                // (DualPipeline convention).
                assert!(
                    rel <= 1e-4,
                    "{tag}: rel-to-max {rel:.3e} exceeded the 1e-4 reassociation band"
                );
            }
            if simd_class.is_some() {
                // Value discriminator: with a live SIMD class each lever
                // must shift SOMETHING (the bisect semantics are real).
                for (ai, (tag, _, _)) in arms.iter().enumerate() {
                    assert!(
                        any_diff[ai],
                        "{tag}: armed arm is bit-identical to scalar on a SIMD host -- vacuous"
                    );
                }
            }
        }
    }

    fn par_prefill_lever_child_body() {
        // One stock call through `par_attention_prefill` (the env-resolved
        // arms), asserted bit-exact against the forced arm pair the env
        // implies, with exact counter deltas (isolated --exact child) and
        // the naive relation per arm class.
        let (nh, nkv, hd, seq, carry) = (32usize, 8usize, 128usize, 130usize, 0usize);
        let kv_len = seq + carry;
        let window = None;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut s = 0x2545_F491u32;
        let mut nxt = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5
        };
        let q: Vec<f32> = (0..seq * nh * hd).map(|_| nxt()).collect();
        let k: Vec<f32> = (0..kv_len * nkv * hd).map(|_| nxt()).collect();
        let v: Vec<f32> = (0..kv_len * nkv * hd).map(|_| nxt()).collect();

        let dot_bisected = std::env::var("TEMPURA_NO_ATTN_DOT_SIMD")
            .map(|v| v != "0")
            .unwrap_or(false);
        let v_bisected = std::env::var("TEMPURA_NO_ATTN_V_AXPY")
            .map(|v| v != "0")
            .unwrap_or(false);
        let simd_class = prefill_simd_class();

        let d0 = PAR_PREFILL_DOT_SIMD_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let d0s = PAR_PREFILL_DOT_SCALAR_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let v0 = PAR_PREFILL_V_SIMD_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let v0s = PAR_PREFILL_V_SCALAR_CALLS.load(std::sync::atomic::Ordering::Relaxed);

        let mut stock = vec![0.0f32; seq * nh * hd];
        par_attention_prefill(
            &q, &k, &v, &mut stock, 1, seq, kv_len, nh, nkv, hd, scale, window,
        );

        let d_simd = PAR_PREFILL_DOT_SIMD_CALLS.load(std::sync::atomic::Ordering::Relaxed) - d0;
        let d_scalar =
            PAR_PREFILL_DOT_SCALAR_CALLS.load(std::sync::atomic::Ordering::Relaxed) - d0s;
        let v_simd = PAR_PREFILL_V_SIMD_CALLS.load(std::sync::atomic::Ordering::Relaxed) - v0;
        let v_scalar = PAR_PREFILL_V_SCALAR_CALLS.load(std::sync::atomic::Ordering::Relaxed) - v0s;

        // Exactly one call past the pool gate: the serving arm counts 1,
        // the other 0.
        let expect_dot_simd = !dot_bisected && simd_class.is_some();
        let expect_v_simd = !v_bisected && simd_class.is_some();
        assert_eq!(d_simd, u64::from(expect_dot_simd), "dot simd counter");
        assert_eq!(d_scalar, u64::from(!expect_dot_simd), "dot scalar counter");
        assert_eq!(v_simd, u64::from(expect_v_simd), "v simd counter");
        assert_eq!(v_scalar, u64::from(!expect_v_simd), "v scalar counter");

        // Stock must equal the forced pair the env implies, bit-exact.
        let forced_dot = if expect_dot_simd {
            PrefillDotArm::Simd
        } else {
            PrefillDotArm::ScalarSeq
        };
        let forced_v = if expect_v_simd {
            PrefillVArm::KvMajorSimd
        } else {
            PrefillVArm::KvMajorScalar
        };
        let mut forced = vec![0.0f32; seq * nh * hd];
        par_attention_prefill_forced(
            forced_dot,
            forced_v,
            simd_class,
            &q,
            &k,
            &v,
            &mut forced,
            1,
            seq,
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            window,
        );
        for (i, (a, b)) in stock.iter().zip(&forced).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "stock vs forced elem {i}");
        }

        // The naive relation: bit-exact on the scalar class (both levers
        // bisected, or a host without SIMD), banded otherwise.
        let mut naive_out = vec![0.0f32; seq * nh * hd];
        naive_attention(
            &q,
            &k,
            &v,
            &mut naive_out,
            1,
            seq,
            kv_len,
            nh,
            nkv,
            hd,
            scale,
            window,
            dot_f32,
        )
        .ok();
        let scalar_class = !expect_dot_simd && !expect_v_simd;
        if scalar_class {
            for (i, (a, b)) in stock.iter().zip(&naive_out).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "scalar-class stock vs naive elem {i}"
                );
            }
        } else {
            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            for (a, b) in stock.iter().zip(&naive_out) {
                max_abs = max_abs.max((a - b).abs());
                max_ref = max_ref.max(b.abs());
            }
            let rel = max_abs / max_ref.max(1e-30);
            assert!(rel <= 1e-4, "armed stock vs naive rel-to-max {rel:.3e}");
        }
        let fp: String = stock
            .iter()
            .map(|x| format!("{:08x}", x.to_bits()))
            .collect();
        println!("PAR_PREFILL_LEVER_FP {fp}");
    }

    /// Child half of `par_prefill_lever_bisect_wiring`; also a live
    /// regression test of the DEFAULT (armed) arms under a plain suite
    /// run (counter deltas use >= there only if other tests share the
    /// process -- the exact-count proof is the parent's isolated child).
    #[test]
    fn par_prefill_lever_child() {
        par_prefill_lever_child_body();
    }

    #[test]
    fn par_prefill_lever_bisect_wiring() {
        // The OnceLock bisects cache the env on first call, so every arm
        // needs its own process. Four children: default (both armed),
        // dot-bisected, v-bisected, both-bisected. Each child asserts
        // its own stock==forced bit-identity, counter deltas, and the
        // naive relation; the PARENT additionally requires the
        // both-bisected child's fingerprint to equal the naive
        // fingerprint's... no -- the child already proved that. The
        // parent's cross-child check is the LEVER NON-VACUITY: on a SIMD
        // host the armed and both-bisected fingerprints differ; on a
        // scalar host they are equal (the arms collapse).
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "attention::tests::par_prefill_lever_child";
        let envs: [Option<[(&str, &str); 2]>; 4] = [
            None,
            Some([
                ("TEMPURA_NO_ATTN_DOT_SIMD", "1"),
                ("TEMPURA_NO_ATTN_V_AXPY", "0"),
            ]),
            Some([
                ("TEMPURA_NO_ATTN_DOT_SIMD", "0"),
                ("TEMPURA_NO_ATTN_V_AXPY", "1"),
            ]),
            Some([
                ("TEMPURA_NO_ATTN_DOT_SIMD", "1"),
                ("TEMPURA_NO_ATTN_V_AXPY", "1"),
            ]),
        ];
        let mut fps = Vec::new();
        for env in envs.iter() {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            match env {
                Some(pairs) => {
                    for (k, v) in pairs {
                        cmd.env(k, v);
                    }
                }
                None => {
                    cmd.env_remove("TEMPURA_NO_ATTN_DOT_SIMD");
                    cmd.env_remove("TEMPURA_NO_ATTN_V_AXPY");
                }
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "child {:?} failed:\nstdout:\n{}\nstderr:\n{}",
                env,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            let fp = stdout
                .split("PAR_PREFILL_LEVER_FP ")
                .nth(1)
                .map(|s| s.trim().to_string())
                .expect("child fingerprint line");
            let fp = fp.split_whitespace().next().unwrap_or(&fp).to_string();
            fps.push(fp);
        }
        let simd_class = prefill_simd_class();
        eprintln!("lever wiring fps on simd_class={simd_class:?}:");
        for (i, fp) in fps.iter().enumerate() {
            eprintln!(
                "  arm[{i}] len={} head={}",
                fp.len(),
                &fp[..16.min(fp.len())]
            );
        }
        if simd_class.is_some() {
            assert_ne!(
                fps[0], fps[3],
                "armed and scalar-class fps must differ on a SIMD host"
            );
            assert_ne!(fps[1], fps[3], "dot-only lever must shift the fingerprint");
            assert_ne!(fps[2], fps[3], "v-only lever must shift the fingerprint");
        } else {
            assert_eq!(
                fps[0], fps[3],
                "scalar host: all arms collapse to the reference class"
            );
        }
    }

    #[test]
    fn test_prefill_simd_class_sigill_audit() {
        // THE SIGILL DISCIPLINE: the 512-bit arms must never be selected
        // without avx512f, and the class probe must track the host (+
        // the TEMPURA_NO_ATTN_AVX512 bisect) exactly. On the laptop this
        // asserts the AVX2-only class; on fishtank (Zen 5) it asserts the
        // 512 class unless the bisect env is set.
        let class = prefill_simd_class();
        #[cfg(target_arch = "x86_64")]
        {
            let has512 = is_x86_feature_detected!("avx512f");
            let has_avx2fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            let avx512_bisected = std::env::var("TEMPURA_NO_ATTN_AVX512")
                .map(|v| v != "0")
                .unwrap_or(false);
            match class {
                Some(PrefillSimdClass::Avx512) => {
                    assert!(has512, "512 arm selected without avx512f -- SIGILL hazard");
                }
                Some(PrefillSimdClass::Avx2) => {
                    assert!(has_avx2fma, "AVX2 class selected without avx2+fma");
                    assert!(
                        !has512 || avx512_bisected,
                        "512 hardware present but class is Avx2 (only legal under the bisect)"
                    );
                }
                None => {
                    assert!(!has_avx2fma, "scalar class selected on an AVX2 host");
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert!(class.is_none(), "non-x86 hosts must keep the scalar class");
        }
    }

    #[test]
    fn test_paged_attention_identity_and_shuffled_match_flash() {
        // The paged reference must be bitwise-identical to the contiguous
        // flash reference when the pool holds the same values -- both with
        // an identity table (in-order pool) and with a SHUFFLED page
        // mapping (identity tables cannot catch index-mapping bugs).
        // kv_len is deliberately ragged vs both FLASH_BC and block_size.
        let (num_heads, num_kv_heads, head_dim) = (4usize, 2usize, 8usize);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let seq_len = 5usize;

        for &(kv_len, block_size) in &[(37usize, 8usize), (64usize, 16usize), (33usize, 4usize)] {
            let stride = num_kv_heads * head_dim;
            // Deterministic LCG data (no RNG dependency).
            let mut s = 0x1234_5678u32;
            let mut nxt = || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5
            };
            let q: Vec<f32> = (0..seq_len * num_heads * head_dim).map(|_| nxt()).collect();
            let k: Vec<f32> = (0..kv_len * stride).map(|_| nxt()).collect();
            let v: Vec<f32> = (0..kv_len * stride).map(|_| nxt()).collect();

            // Contiguous reference.
            let mut flash = vec![0.0f32; seq_len * num_heads * head_dim];
            flash_attention(
                &q,
                &k,
                &v,
                &mut flash,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                dot_f32,
            )
            .unwrap();

            let num_blocks = kv_len.div_ceil(block_size);
            let pool_rows = num_blocks * block_size;
            // Scatter contiguous K/V into a pool under a given page map.
            let scatter = |contig: &[f32], table: &[u32]| -> Vec<f32> {
                let mut pool = vec![0.0f32; pool_rows * stride];
                for tok in 0..kv_len {
                    let page = table[tok / block_size] as usize;
                    let dst = (page * block_size + tok % block_size) * stride;
                    pool[dst..dst + stride]
                        .copy_from_slice(&contig[tok * stride..(tok + 1) * stride]);
                }
                pool
            };

            // Identity table.
            let ident: Vec<u32> = (0..num_blocks as u32).collect();
            let mut out = vec![0.0f32; seq_len * num_heads * head_dim];
            CpuPagedAttention
                .forward_paged(
                    &q,
                    &scatter(&k, &ident),
                    &scatter(&v, &ident),
                    &ident,
                    block_size,
                    &mut out,
                    seq_len,
                    kv_len,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    0.0,
                    None,
                )
                .unwrap();
            for (i, (a, b)) in out.iter().zip(&flash).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "identity table kv={kv_len} bs={block_size} elem {i}: {a} vs {b}"
                );
            }

            // Shuffled pages (rotation by 1 mod num_blocks -- a non-trivial
            // permutation that avoids fixed points when num_blocks > 1).
            let shuf: Vec<u32> = (0..num_blocks)
                .map(|i| ((i + 1) % num_blocks) as u32)
                .collect();
            let mut out = vec![0.0f32; seq_len * num_heads * head_dim];
            CpuPagedAttention
                .forward_paged(
                    &q,
                    &scatter(&k, &shuf),
                    &scatter(&v, &shuf),
                    &shuf,
                    block_size,
                    &mut out,
                    seq_len,
                    kv_len,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    0.0,
                    None,
                )
                .unwrap();
            for (i, (a, b)) in out.iter().zip(&flash).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "shuffled table kv={kv_len} bs={block_size} elem {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn test_paged_attention_softcap_matches_softcap_reference() {
        // The paged path's softcap branch must agree with the contiguous
        // CpuAttentionSoftcap reference on the same values.
        let (num_heads, num_kv_heads, head_dim) = (2usize, 1usize, 8usize);
        let seq_len = 5usize;
        let kv_len = 37usize;
        let block_size = 4usize;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let cap = 5.0f32;

        let mut s = 0x5EED_u32;
        let mut nxt = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5
        };
        let q: Vec<f32> = (0..seq_len * num_heads * head_dim).map(|_| nxt()).collect();
        let k: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|_| nxt())
            .collect();
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|_| nxt())
            .collect();

        // Contiguous reference with softcapping.
        let mut ref_out = vec![0.0f32; seq_len * num_heads * head_dim];
        CpuAttentionSoftcap::new(cap)
            .forward(
                &q,
                &k,
                &v,
                &mut ref_out,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();

        // Paged: identity table over the same values (in-order pool, padded).
        let stride = num_kv_heads * head_dim;
        let num_blocks = kv_len.div_ceil(block_size);
        let mut pool = vec![0.0f32; num_blocks * block_size * stride];
        pool[..kv_len * stride].copy_from_slice(&k);
        let mut vpool = vec![0.0f32; num_blocks * block_size * stride];
        vpool[..kv_len * stride].copy_from_slice(&v);
        let ident: Vec<u32> = (0..num_blocks as u32).collect();

        let mut out = vec![0.0f32; seq_len * num_heads * head_dim];
        CpuPagedAttention
            .forward_paged(
                &q,
                &pool,
                &vpool,
                &ident,
                block_size,
                &mut out,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                cap,
                None,
            )
            .unwrap();

        let mut max_abs = 0.0f32;
        for (i, (a, b)) in out.iter().zip(&ref_out).enumerate() {
            let d = (a - b).abs();
            assert!(d < 1e-5, "softcap paged elem {i}: {a} vs {b} (d={d})");
            max_abs = max_abs.max(d);
        }
        // Sanity: the cap must actually be active -- the no-cap paged output
        // differs from the softcapped reference more than the capped one.
        let mut nocap = vec![0.0f32; seq_len * num_heads * head_dim];
        CpuPagedAttention
            .forward_paged(
                &q,
                &pool,
                &vpool,
                &ident,
                block_size,
                &mut nocap,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                0.0,
                None,
            )
            .unwrap();
        let nocap_diff = nocap
            .iter()
            .zip(&ref_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            nocap_diff > max_abs,
            "softcap inactive: nocap_diff={nocap_diff} capped_diff={max_abs}"
        );
    }

    #[test]
    fn test_paged_attention_window_binds_and_matches_reference() {
        // The f32 PAGED route's SWA window (the R4b surfaced item, closed
        // here): forward_paged must APPLY the window — the standing
        // signature had no window param and attended the FULL cache at
        // every seq. Legs: (a) banded agreement with the contiguous
        // windowed reference (CpuAttentionSoftcap::forward_windowed —
        // the same naive body the engine's contiguous softcap arm now
        // routes), at a shape where the window BINDS and crosses both
        // FLASH_BC tile and block boundaries; (b) the POISON
        // discriminator — out-of-window pool rows are INVISIBLE
        // bit-exactly, an in-window row is NOT (the standing arm fails
        // both: full attention reads every row); (c) window=None keeps
        // the standing full-cache class.
        let (num_heads, num_kv_heads, head_dim) = (2usize, 1usize, 8usize);
        let seq_len = 5usize;
        let kv_len = 37usize;
        let block_size = 4usize;
        let window = 11usize;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let cap = 5.0f32;

        let mut s = 0x5EED_u32;
        let mut nxt = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5
        };
        let q: Vec<f32> = (0..seq_len * num_heads * head_dim).map(|_| nxt()).collect();
        let k: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|_| nxt())
            .collect();
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|_| nxt())
            .collect();

        // Contiguous windowed reference (softcap + window together: the
        // gemma-2 class the engine's fixed softcap arm serves).
        let mut ref_win = vec![0.0f32; seq_len * num_heads * head_dim];
        CpuAttentionSoftcap::new(cap)
            .forward_windowed(
                &q,
                &k,
                &v,
                &mut ref_win,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                window,
            )
            .unwrap();
        // Full-cache reference (the standing paged class).
        let mut ref_full = vec![0.0f32; seq_len * num_heads * head_dim];
        CpuAttentionSoftcap::new(cap)
            .forward(
                &q,
                &k,
                &v,
                &mut ref_full,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();
        // The window must actually BIND at this shape (non-vacuity of
        // leg (a): the two references differ well beyond the band).
        let mut ref_gap = 0.0f32;
        for (a, b) in ref_win.iter().zip(&ref_full) {
            ref_gap = ref_gap.max((a - b).abs());
        }
        assert!(
            ref_gap > 1e-5,
            "window never binds at this shape (ref_gap={ref_gap}) -- test is vacuous"
        );

        // Paged pool over the same values (identity table, padded).
        let stride = num_kv_heads * head_dim;
        let num_blocks = kv_len.div_ceil(block_size);
        let pool_len = num_blocks * block_size * stride;
        let mut pool = vec![0.0f32; pool_len];
        pool[..kv_len * stride].copy_from_slice(&k);
        let mut vpool = vec![0.0f32; pool_len];
        vpool[..kv_len * stride].copy_from_slice(&v);
        let ident: Vec<u32> = (0..num_blocks as u32).collect();

        let run = |kp: &[f32], vp: &[f32], win: Option<usize>| -> Vec<f32> {
            let mut out = vec![0.0f32; seq_len * num_heads * head_dim];
            CpuPagedAttention
                .forward_paged(
                    &q,
                    kp,
                    vp,
                    &ident,
                    block_size,
                    &mut out,
                    seq_len,
                    kv_len,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                    cap,
                    win,
                )
                .unwrap();
            out
        };

        // (a) windowed paged vs windowed contiguous: the flash-order
        // tolerance class (the standing paged-vs-contiguous pin's band).
        let out_win = run(&pool, &vpool, Some(window));
        for (i, (a, b)) in out_win.iter().zip(&ref_win).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "windowed paged elem {i}: {a} vs {b} (d={})",
                (a - b).abs()
            );
        }

        // (b) POISON: rows 0..=21 are out-of-window for EVERY query row
        // (window_start(s) = 22 + s); poisoning them must not move the
        // output by one bit (the masked branch never dereferences them).
        let mut kp = pool.clone();
        let mut vp = vpool.clone();
        for row in 0..22 {
            kp[row * stride..(row + 1) * stride].fill(1e30);
            vp[row * stride..(row + 1) * stride].fill(-1e30);
        }
        let out_poison = run(&kp, &vp, Some(window));
        for (i, (a, b)) in out_poison.iter().zip(&out_win).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "out-of-window poison leaked at elem {i} — the paged window is not applied"
            );
        }
        // In-window row 30 is visible at EVERY query row (22 <= 30 <=
        // 32 + s for all s): poisoning it must move the output.
        let mut kp2 = pool.clone();
        for row in 30..31 {
            kp2[row * stride..(row + 1) * stride].fill(1e30);
        }
        let out_inwin = run(&kp2, &vpool, Some(window));
        assert_ne!(
            out_inwin.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out_win.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "in-window poison must be visible — the window test is vacuous otherwise"
        );

        // (c) window=None: the standing full-cache class.
        let out_none = run(&pool, &vpool, None);
        for (i, (a, b)) in out_none.iter().zip(&ref_full).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "full-cache paged elem {i}: {a} vs {b} (d={})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn test_paged_attention_rejects_short_block_table() {
        let r = CpuPagedAttention.forward_paged(
            &[0.0; 8],
            &[0.0; 64],
            &[0.0; 64],
            &[0, 1],
            16,
            &mut [0.0; 8],
            1,
            33,
            1,
            1,
            8,
            1.0,
            0.0, // softcap
            None,
        ); // kv_len 33 needs 3 blocks at bs=16
        assert!(r.is_err());
    }

    #[test]
    fn alibi_slopes_positive_and_decreasing() {
        // Replaces the alibi_slopes_positive/decreasing Kani harnesses (see
        // the note in kani_proofs): powf chains are bit-blasted by CBMC and
        // need 20+ GB; the properties are float-transcendental, so they run
        // here over the same bounded domain.
        for n_heads in 1usize..=8 {
            for max_bias in [0.5f32, 1.0, 2.0, 4.0, 8.0, 16.0] {
                let slopes = alibi_slopes(n_heads, max_bias);
                assert_eq!(slopes.len(), n_heads);
                for &s in &slopes {
                    assert!(s > 0.0, "n={n_heads} bias={max_bias}: {slopes:?}");
                }
                if n_heads == 2 || n_heads == 4 || n_heads == 8 {
                    // Power-of-two heads: single geometric series.
                    for i in 1..slopes.len() {
                        assert!(
                            slopes[i] <= slopes[i - 1],
                            "n={n_heads} bias={max_bias}: {slopes:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_single_head_self_attention() {
        let attn = CpuAttention;
        let head_dim = 4;
        let seq_len = 2;
        let q = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let k = q.clone();
        let v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut output = vec![0.0; seq_len * head_dim];

        attn.forward(
            &q,
            &k,
            &v,
            &mut output,
            1,
            seq_len,
            seq_len,
            1,
            1,
            head_dim,
            1.0 / (head_dim as f32).sqrt(),
        )
        .unwrap();

        // output should be weighted combination of v rows
        assert_eq!(output.len(), 8);
        // first token attends more to itself (q[0] dot k[0] > q[0] dot k[1])
        assert!(output[0] < 3.0); // closer to v[0]=1 than v[4]=5
    }

    #[test]
    fn test_sliding_window_attention() {
        let attn = CpuAttention;
        let head_dim = 4;
        let seq_len = 4;
        let num_heads = 1;
        let num_kv_heads = 1;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..seq_len * head_dim).map(|i| (i as f32) * 0.1).collect();
        let k = q.clone();
        let v: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| (i as f32 + 1.0) * 0.1)
            .collect();

        let mut out_full = vec![0.0f32; seq_len * head_dim];
        attn.forward(
            &q,
            &k,
            &v,
            &mut out_full,
            1,
            seq_len,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
        .unwrap();

        let mut out_windowed = vec![0.0f32; seq_len * head_dim];
        attn.forward_windowed(
            &q,
            &k,
            &v,
            &mut out_windowed,
            1,
            seq_len,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            2,
        )
        .unwrap();

        // Token 0: window=2 but only 1 token visible -> same as full
        for d in 0..head_dim {
            assert!(
                (out_full[d] - out_windowed[d]).abs() < 1e-5,
                "token 0 dim {d}: full={} windowed={}",
                out_full[d],
                out_windowed[d]
            );
        }

        // Token 3: full attention sees all 4 tokens, windowed sees only tokens 2-3
        // Outputs should differ because windowed ignores tokens 0-1
        let tok3_full = &out_full[3 * head_dim..4 * head_dim];
        let tok3_wind = &out_windowed[3 * head_dim..4 * head_dim];
        let max_diff: f32 = tok3_full
            .iter()
            .zip(tok3_wind)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_diff > 1e-3,
            "token 3 should differ between full and windowed attention (max_diff={max_diff})"
        );
    }

    #[test]
    fn test_sliding_window_large_window_equals_full() {
        let attn = CpuAttention;
        let head_dim = 4;
        let seq_len = 4;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..seq_len * head_dim).map(|i| (i as f32) * 0.1).collect();
        let k = q.clone();
        let v = q.clone();

        let mut out_full = vec![0.0f32; seq_len * head_dim];
        attn.forward(
            &q,
            &k,
            &v,
            &mut out_full,
            1,
            seq_len,
            seq_len,
            1,
            1,
            head_dim,
            scale,
        )
        .unwrap();

        let mut out_windowed = vec![0.0f32; seq_len * head_dim];
        attn.forward_windowed(
            &q,
            &k,
            &v,
            &mut out_windowed,
            1,
            seq_len,
            seq_len,
            1,
            1,
            head_dim,
            scale,
            1000,
        )
        .unwrap();

        for i in 0..out_full.len() {
            assert!(
                (out_full[i] - out_windowed[i]).abs() < 1e-6,
                "large window should equal full attention at {i}"
            );
        }
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        /// Deterministic LCG rows for the lever prop tests (no RNG dep).
        fn lcg_rows(seed: u64, n: usize) -> (Vec<f32>, Vec<f32>) {
            let mut s = seed;
            let mut nxt = move || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
            };
            (
                (0..n).map(|_| nxt()).collect(),
                (0..n).map(|_| nxt()).collect(),
            )
        }

        proptest! {
            /// SCAFFOLD SIMD R1-②: the SIMD dot vs the strict chain is a
            /// REASSOCIATION class -- bounded by the cancellation-aware
            /// term-sum bound (the q6k-mmq lesson: rel-to-result
            /// false-positives on cancellative sums), never bit-exact on
            /// SIMD hosts at n >= 32.
            #[test]
            fn prop_vec_dot_f32_simd_within_reassociation_band(
                seed in any::<u64>(),
                n in 32usize..257,
            ) {
                let (x, y) = lcg_rows(seed ^ 0xD07, n);
                let chain: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
                let simd = crate::ggml::vec_llama::vec_dot_f32(&x, &y);
                prop_assert!(chain.is_finite() && simd.is_finite());
                let absum: f64 = x
                    .iter()
                    .zip(&y)
                    .map(|(a, b)| ((a * b) as f64).abs())
                    .sum();
                prop_assert!(
                    ((chain - simd) as f64) <= 1e-4 * absum + 1e-6,
                    "chain={chain} simd={simd} absum={absum}"
                );
            }

            /// SCAFFOLD SIMD R1-③: the FMA axpy vs the mul+add scalar form
            /// -- per element the delta is bounded by the fused-rounding
            /// gap (one rounding of s*v vs two), i.e. a small multiple of
            /// the term's ulp.
            #[test]
            fn prop_axpy_fma_within_fusion_band(
                seed in any::<u64>(),
                n in 32usize..257,
                scale in -8.0f32..8.0,
            ) {
                let (v, _) = lcg_rows(seed ^ 0xA9, n);
                let mut scalar = vec![0.25f32; n];
                let mut simd = vec![0.25f32; n];
                for d in 0..n {
                    scalar[d] += scale * v[d];
                }
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                        axpy_avx2(&mut simd, &v, scale);
                    } else {
                        for d in 0..n {
                            simd[d] += scale * v[d];
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for d in 0..n {
                    simd[d] += scale * v[d];
                }
                for d in 0..n {
                    let term = (scale * v[d]).abs();
                    // ulp-based bound: the fused single-rounding vs the
                    // mul+add double-rounding differ by at most a few
                    // ulps of the accumulator + term magnitudes.
                    let bound = (scalar[d].abs() + term) * 8.0 * f32::EPSILON + 1e-8;
                    prop_assert!(
                        (scalar[d] - simd[d]).abs() <= bound,
                        "d={d} scalar={} simd={} term={term} bound={bound}",
                        scalar[d],
                        simd[d]
                    );
                }
            }
        }

        proptest! {
            #[test]
            fn prop_attention_output_bounded(
                head_dim in 2usize..8usize,
            ) {
                let attn = CpuAttention;
                let seq_len = 2;
                let q = vec![0.1f32; seq_len * head_dim];
                let k = vec![0.1f32; seq_len * head_dim];
                let v: Vec<f32> = (0..seq_len * head_dim).map(|i| (i as f32) * 0.1).collect();
                let mut output = vec![0.0f32; seq_len * head_dim];
                let scale = 1.0 / (head_dim as f32).sqrt();
                attn.forward(&q, &k, &v, &mut output, 1, seq_len, seq_len, 1, 1, head_dim, scale).unwrap();
                let v_max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let v_min = v.iter().cloned().fold(f32::INFINITY, f32::min);
                for (i, &o) in output.iter().enumerate() {
                    prop_assert!(o >= v_min - 1e-4 && o <= v_max + 1e-4,
                        "output[{i}]={o} outside value range [{v_min}, {v_max}]");
                }
            }
        }
    }

    #[test]
    fn test_causal_masking_prefill_matches_sequential() {
        let attn = CpuAttention;
        let head_dim = 4;
        let num_heads = 1;
        let num_kv_heads = 1;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q_data = vec![
            1.0, 0.0, 0.0, 0.0, // token 0
            0.0, 1.0, 0.0, 0.0, // token 1
            0.0, 0.0, 1.0, 0.0, // token 2
        ];
        let k_data = q_data.clone();
        let v_data = vec![
            1.0, 2.0, 3.0, 4.0, // token 0
            5.0, 6.0, 7.0, 8.0, // token 1
            9.0, 10.0, 11.0, 12.0, // token 2
        ];

        // Prefill: all 3 tokens at once (causal masked)
        let mut prefill_out = vec![0.0f32; 3 * head_dim];
        attn.forward(
            &q_data,
            &k_data,
            &v_data,
            &mut prefill_out,
            1,
            3,
            3,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
        .unwrap();

        // Sequential: process one token at a time, accumulating KV
        // Token 0: attends only to itself
        let mut seq_out_0 = vec![0.0f32; head_dim];
        attn.forward(
            &q_data[0..head_dim],
            &k_data[0..head_dim],
            &v_data[0..head_dim],
            &mut seq_out_0,
            1,
            1,
            1,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
        .unwrap();

        // Token 1: attends to tokens 0-1
        let mut seq_out_1 = vec![0.0f32; head_dim];
        attn.forward(
            &q_data[head_dim..2 * head_dim],
            &k_data[0..2 * head_dim],
            &v_data[0..2 * head_dim],
            &mut seq_out_1,
            1,
            1,
            2,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
        .unwrap();

        // Token 2: attends to tokens 0-2
        let mut seq_out_2 = vec![0.0f32; head_dim];
        attn.forward(
            &q_data[2 * head_dim..3 * head_dim],
            &k_data[0..3 * head_dim],
            &v_data[0..3 * head_dim],
            &mut seq_out_2,
            1,
            1,
            3,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
        .unwrap();

        // Prefill output for each position must match sequential output
        for d in 0..head_dim {
            assert!(
                (prefill_out[d] - seq_out_0[d]).abs() < 1e-5,
                "pos 0, dim {d}: prefill={} seq={}",
                prefill_out[d],
                seq_out_0[d]
            );
            assert!(
                (prefill_out[head_dim + d] - seq_out_1[d]).abs() < 1e-5,
                "pos 1, dim {d}: prefill={} seq={}",
                prefill_out[head_dim + d],
                seq_out_1[d]
            );
            assert!(
                (prefill_out[2 * head_dim + d] - seq_out_2[d]).abs() < 1e-5,
                "pos 2, dim {d}: prefill={} seq={}",
                prefill_out[2 * head_dim + d],
                seq_out_2[d]
            );
        }
    }

    #[test]
    fn test_cpu_attention_precision_matrix() {
        let head_dim = 128;
        let seq_len = 1;
        let kv_len = 16;
        let num_heads = 4;
        let num_kv_heads = 2;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..seq_len * num_heads * head_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.3)
            .collect();
        let k: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
            .collect();

        let run = |attn: &dyn Attention| -> Vec<f32> {
            let mut out = vec![0.0f32; seq_len * num_heads * head_dim];
            attn.forward(
                &q,
                &k,
                &v,
                &mut out,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();
            out
        };

        let ref_out = run(&CpuAttention);
        let f16_naive = run(&CpuAttentionF16);
        let f32_flash = run(&CpuFlashAttention);
        let f16_flash = run(&CpuFlashAttentionF16);

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        let d_f16_naive = max_diff(&ref_out, &f16_naive);
        let d_f32_flash = max_diff(&ref_out, &f32_flash);
        let d_f16_flash = max_diff(&ref_out, &f16_flash);
        let d_f16_cross = max_diff(&f16_naive, &f16_flash);

        eprintln!("  naive-f32 vs naive-f16:  {d_f16_naive:.6}");
        eprintln!("  naive-f32 vs flash-f32:  {d_f32_flash:.6}");
        eprintln!("  naive-f32 vs flash-f16:  {d_f16_flash:.6}");
        eprintln!("  naive-f16 vs flash-f16:  {d_f16_cross:.6}");

        // f32 flash must match f32 naive exactly (same precision, different algorithm)
        assert!(
            d_f32_flash < 1e-5,
            "flash-f32 diverges from naive-f32: {d_f32_flash}"
        );
        // f16 variants must match each other (same precision, different algorithm)
        assert!(
            d_f16_cross < 1e-5,
            "naive-f16 diverges from flash-f16: {d_f16_cross}"
        );
        // f16 vs f32 should differ (proving f16 truncation has an effect) but not wildly
        assert!(
            d_f16_naive > 1e-6,
            "f16 truncation should have measurable effect"
        );
        assert!(d_f16_naive < 0.1, "f16 divergence too large: {d_f16_naive}");
    }

    #[test]
    fn test_alibi_slopes_power_of_two_heads() {
        // 8 heads, max_bias=8 -> standard ALiBi slopes
        // n_head_log2=8, m0 = 2^(-8/8) = 0.5
        // slopes: 0.5^1, 0.5^2, ..., 0.5^8
        let slopes = alibi_slopes(8, 8.0);
        assert_eq!(slopes.len(), 8);
        let expected = [
            0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625,
        ];
        for (i, (&got, &want)) in slopes.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "slope[{i}]: got={got}, want={want}"
            );
        }
    }

    #[test]
    fn test_alibi_slopes_non_power_of_two_heads() {
        // 6 heads, max_bias=8 -> n_head_log2=4
        // m0 = 2^(-8/4) = 0.25
        // m1 = 2^(-8/2/4) = 2^(-1) = 0.5
        // heads 0..3: m0^(h+1) = 0.25, 0.0625, 0.015625, 0.00390625
        // heads 4..5: m1^(2*(h-4)+1) = 0.5^1, 0.5^3
        let slopes = alibi_slopes(6, 8.0);
        assert_eq!(slopes.len(), 6);
        assert!((slopes[0] - 0.25).abs() < 1e-6);
        assert!((slopes[1] - 0.0625).abs() < 1e-6);
        assert!((slopes[4] - 0.5).abs() < 1e-6);
        assert!((slopes[5] - 0.125).abs() < 1e-6);
    }

    #[test]
    fn test_alibi_slopes_no_bias() {
        let slopes = alibi_slopes(4, 0.0);
        assert!(slopes.iter().all(|&s| s == 1.0));
    }

    #[test]
    fn test_alibi_attention_biases_scores() {
        let head_dim = 4;
        let seq_len = 1;
        let kv_len = 4;
        let num_heads = 2;
        let num_kv_heads = 2;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Uniform Q and K so all dot products are equal -> without ALiBi,
        // attention weights would be uniform over visible positions.
        let q = vec![1.0f32; seq_len * num_heads * head_dim];
        let k = vec![1.0f32; kv_len * num_kv_heads * head_dim];
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| i as f32)
            .collect();

        // Without ALiBi
        let baseline = CpuAttentionGgml;
        let mut out_baseline = vec![0.0f32; seq_len * num_heads * head_dim];
        baseline
            .forward(
                &q,
                &k,
                &v,
                &mut out_baseline,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();

        // With ALiBi (max_bias=8)
        let alibi = CpuAttentionAlibi::new(num_heads, 8.0);
        let mut out_alibi = vec![0.0f32; seq_len * num_heads * head_dim];
        alibi
            .forward(
                &q,
                &k,
                &v,
                &mut out_alibi,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();

        // ALiBi should shift attention toward more recent tokens (higher positions)
        // so output should differ from uniform baseline
        let max_diff: f32 = out_baseline
            .iter()
            .zip(&out_alibi)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_diff > 0.01,
            "ALiBi should change attention output (max_diff={max_diff})"
        );
    }

    #[test]
    fn test_alibi_recency_bias() {
        // ALiBi adds slope*(k_pos - q_pos) which is negative for past tokens,
        // more negative the further away. This biases attention toward recent tokens.
        let head_dim = 4;
        let seq_len = 1;
        let kv_len = 8;
        let num_heads = 1;
        let num_kv_heads = 1;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q = vec![0.5f32; seq_len * num_heads * head_dim];
        let k = vec![0.5f32; kv_len * num_kv_heads * head_dim];
        // V = [0,0,0,0, 1,1,1,1, ...] -- later tokens have higher values
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (i / head_dim) as f32)
            .collect();

        // Strong ALiBi slope
        let alibi = CpuAttentionAlibi::new(num_heads, 8.0);
        let mut out_alibi = vec![0.0f32; seq_len * num_heads * head_dim];
        alibi
            .forward(
                &q,
                &k,
                &v,
                &mut out_alibi,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();

        // Without ALiBi, uniform weights -> mean value ~= 3.5
        // With ALiBi, recency bias -> output should be > 3.5 (biased toward later tokens)
        let mean_val = out_alibi.iter().sum::<f32>() / out_alibi.len() as f32;
        assert!(
            mean_val > 3.5,
            "ALiBi should bias toward recent tokens, got mean={mean_val}"
        );
    }

    #[test]
    fn test_masked_attention_matches_causal() {
        let head_dim = 4;
        let seq_len = 3;
        let kv_len = 3;
        let num_heads = 1;
        let num_kv_heads = 1;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..seq_len * num_heads * head_dim)
            .map(|i| (i as f32) * 0.1 + 0.1)
            .collect();
        let k = q.clone();
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (i as f32 + 1.0) * 0.2)
            .collect();

        // Causal output from CpuAttentionGgml
        let causal = CpuAttentionGgml;
        let mut out_causal = vec![0.0f32; seq_len * num_heads * head_dim];
        causal
            .forward(
                &q,
                &k,
                &v,
                &mut out_causal,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();

        // Build equivalent causal mask: lower-triangular = 0, upper = -inf
        let mut mask = vec![0.0f32; seq_len * kv_len];
        for s in 0..seq_len {
            for kv_s in 0..kv_len {
                if kv_s > s {
                    mask[s * kv_len + kv_s] = f32::NEG_INFINITY;
                }
            }
        }

        let masked = CpuAttentionMasked;
        let mut out_masked = vec![0.0f32; seq_len * num_heads * head_dim];
        masked
            .forward_with_mask(
                &q,
                &k,
                &v,
                &mut out_masked,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                &mask,
            )
            .unwrap();

        for i in 0..out_causal.len() {
            assert!(
                (out_causal[i] - out_masked[i]).abs() < 1e-5,
                "causal vs masked differ at {i}: causal={}, masked={}",
                out_causal[i],
                out_masked[i]
            );
        }
    }

    #[test]
    fn test_masked_attention_bidirectional() {
        // Mask with all zeros = bidirectional (no masking)
        let head_dim = 4;
        let seq_len = 3;
        let kv_len = 3;
        let num_heads = 1;
        let num_kv_heads = 1;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let k = q.clone();
        let v: Vec<f32> = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];

        // All-zero mask = attend everywhere
        let mask = vec![0.0f32; seq_len * kv_len];
        let masked = CpuAttentionMasked;
        let mut out = vec![0.0f32; seq_len * num_heads * head_dim];
        masked
            .forward_with_mask(
                &q,
                &k,
                &v,
                &mut out,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                &mask,
            )
            .unwrap();

        // Token 0 with bidirectional mask can see all 3 tokens,
        // causal would only see token 0. So token 0's output should reflect all V rows.
        // With causal, out[0..4] = v[0..4] = [1,2,3,4] exactly.
        // With bidirectional, it's a weighted mix of all V rows.
        // Use CpuAttention (sequential, not parallel) to avoid thread-pool non-determinism.
        let causal = CpuAttention;
        let mut out_causal = vec![0.0f32; seq_len * num_heads * head_dim];
        causal
            .forward(
                &q,
                &k,
                &v,
                &mut out_causal,
                1,
                seq_len,
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();

        // Token 0 should differ (bidirectional sees more tokens)
        let diff_tok0: f32 = (0..head_dim)
            .map(|d| (out[d] - out_causal[d]).abs())
            .fold(0.0, f32::max);
        assert!(
            diff_tok0 > 0.1,
            "bidirectional mask should differ from causal for token 0 (diff={diff_tok0})"
        );

        // Token 2 (last) should match exactly: causal and bidirectional both see all 3 tokens.
        let off = 2 * head_dim;
        let diff_tok2: f32 = (0..head_dim)
            .map(|d| (out[off + d] - out_causal[off + d]).abs())
            .fold(0.0, f32::max);
        assert!(
            diff_tok2 < 1e-4,
            "last token should match causal (diff={diff_tok2})"
        );
    }

    #[test]
    fn test_softcapping_reduces_extreme_scores() {
        let cap = 5.0f32;
        let head_dim = 4;
        let seq_len = 1;
        let kv_len = 2;

        // Large Q and K values to produce extreme scores
        let q = vec![20.0, 20.0, 20.0, 20.0];
        let k = vec![20.0, 20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0];
        let v = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

        let scale = 1.0 / (head_dim as f32).sqrt();
        // Normal score0 = dot(q,k0)*scale = 1600*0.5 = 800
        // Normal score1 = dot(q,k1)*scale = 80*0.5 = 40
        // Huge gap => normal attention puts ~100% on key0
        // Softcap: tanh(800/5)*5 ~= 5.0, tanh(40/5)*5 ~= 5.0 (both saturated)
        // So softcapped attention is ~50/50 between the two keys

        let mut out_normal = vec![0.0f32; head_dim];
        CpuAttentionGgml
            .forward(
                &q,
                &k,
                &v,
                &mut out_normal,
                1,
                seq_len,
                kv_len,
                1,
                1,
                head_dim,
                scale,
            )
            .unwrap();

        let mut out_softcap = vec![0.0f32; head_dim];
        CpuAttentionSoftcap::new(cap)
            .forward(
                &q,
                &k,
                &v,
                &mut out_softcap,
                1,
                seq_len,
                kv_len,
                1,
                1,
                head_dim,
                scale,
            )
            .unwrap();

        let diff: f32 = (0..head_dim)
            .map(|d| (out_normal[d] - out_softcap[d]).abs())
            .fold(0.0, f32::max);
        assert!(
            diff > 0.01,
            "softcapping should change attention output (diff={diff})"
        );

        // Softcapped output should be closer to the average of the two V rows
        // than the normal output (which heavily favors V[0])
        let avg_v0 = 0.5;
        let normal_dist = (out_normal[0] - avg_v0).abs();
        let softcap_dist = (out_softcap[0] - avg_v0).abs();
        assert!(softcap_dist < normal_dist,
            "softcapped output should be more uniform: normal_dist={normal_dist}, softcap_dist={softcap_dist}");
    }

    #[test]
    fn test_softcapping_tanh_clamps_extreme_values() {
        let cap = 10.0f32;
        let large_val = 1000.0f32;
        let result = (large_val / cap).tanh() * cap;
        assert!(
            (result - cap).abs() < 0.01,
            "tanh(x/cap)*cap should approach cap for large x: got {result}"
        );

        let small_val = 0.1f32;
        let result_small = (small_val / cap).tanh() * cap;
        assert!((result_small - small_val).abs() < 0.01,
            "tanh(x/cap)*cap should approximate x for small x: got {result_small}, expected ~{small_val}");
    }
}
