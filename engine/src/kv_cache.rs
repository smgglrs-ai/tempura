#[cfg(target_arch = "x86_64")]
use std::arch::is_x86_feature_detected;
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};

use crate::config::ModelConfig;
use tempura_kernels::turboquant::{CompressedKV, KvCacheCompressor};

pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub k_f16: Vec<Vec<u16>>,
    pub v_f16: Vec<Vec<u16>>,
    pub use_f16: bool,
    pub seq_len: usize,
    pub position_offset: i64,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    /// Per-slot head dim (uniform except Gemma-4, whose full-attention
    /// slots run a wider head than the SWA slots).
    head_dims: Vec<usize>,
    max_seq_len: usize,
    compressor: Option<Box<dyn KvCacheCompressor>>,
    k_compressed: Vec<Option<CompressedKV>>,
    v_compressed: Vec<Option<CompressedKV>>,
    compressed: bool,
}

/// F32 -> f16 BITS, round-to-nearest-even (F16C SIMD when available).
/// Shared by the CPU f16 KV storage and the serving prefix-cache upload
/// (the swap_in reseed path was a scalar per-element loop -- hundreds of
/// ms on long prompts, on the TTFT critical path).
pub(crate) fn f32_slice_to_f16_bits(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("f16c") {
            // SAFETY: feature detected; the helper handles the tail
            // element-wise and both slices have equal length.
            unsafe {
                f32_slice_to_f16(src, dst);
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = half::f16::from_f32(s).to_bits();
    }
}

/// F16 bits -> f32 (F16C SIMD when available).  The D2H mirror-sync
/// companion of [`f32_slice_to_f16_bits`].
pub(crate) fn f16_bits_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("f16c") {
            unsafe {
                f16_slice_to_f32(src, dst);
            }
            return;
        }
    }
    for (d, &h) in dst.iter_mut().zip(src.iter()) {
        *d = half::f16::from_bits(h).to_f32();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src.as_ptr().add(i));
        let h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        let v = _mm_set_ss(src[i]);
        let h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        dst[i] = _mm_extract_epi16(h, 0) as u16;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        let v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
        i += 8;
    }
    while i < n {
        let h = _mm_set1_epi16(src[i] as i16);
        let v = _mm_cvtph_ps(h);
        dst[i] = _mm_cvtss_f32(v);
        i += 1;
    }
}

/// Round f32 K/V rows through the cache's f16 storage class IN PLACE —
/// the value-identical twin of appending into an f16 `KvCache` and
/// reading it back. The paged-resident decode arm (branch
/// pd-paged-decode) applies this before `PagedKvCache::append_kv` so its
/// f32 pages hold EXACTLY the values the contiguous f16 cache would have
/// held — bit-exactness vs the monolithic serving path (found via
/// pd-server-equivalence on gemma-3-1b: use_f16_kv models round every
/// appended row to f16; the paged pool kept raw f32 and diverged from the
/// first decode step).
pub fn f16_storage_roundtrip(buf: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") {
        let mut tmp = vec![0u16; buf.len()];
        unsafe {
            f32_slice_to_f16(buf, &mut tmp);
            f16_slice_to_f32(&tmp, buf);
        }
    }
}

pub fn append_f32_as_f16(dst: &mut [u16], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") {
        unsafe {
            f32_slice_to_f16(src, dst);
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let bits = s.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let frac = (bits >> 13) & 0x3ff;
        *d = if exp <= 0 {
            sign as u16
        } else if exp >= 31 {
            (sign | 0x7c00) as u16
        } else {
            (sign | ((exp as u32) << 10) | frac) as u16
        };
    }
}

impl KvCache {
    pub fn new(config: &ModelConfig) -> Self {
        let num_cache_layers = config.kv_cache_slot_count();
        let head_dims = config.kv_cache_head_dims();
        let slot_size = |l: usize| config.max_seq_len * config.num_kv_heads * head_dims[l];
        // llama.cpp always stores KV cache in F16. Use F16 when the model config
        // requests it (set by the GGUF loader for LLaMA-family models) or for
        // SquaredRelu (BitNet). The tiny_test() config leaves use_f16_kv=false
        // so tests continue to use the F32 path.
        // On non-x86_64 there is no F16C; F16 KV storage stays off until the
        // NEON f16 attention path lands (attention.rs has NEON dot/add f16
        // helpers, but the KV store itself uses scalar f32 here for now).
        #[cfg(target_arch = "x86_64")]
        let f16c_ok = is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let f16c_ok = false;
        // TEMPURA_CPU_KV_F32=1 pins f32 storage (the TP round-26 gate's
        // mono arm: the sharded forward's v1 contiguous-KV path rejects
        // use_f16_kv, so the comparison pins BOTH arms to one class —
        // the same bisect-knob discipline as the GPU pool's
        // TEMPURA_KV_F32).
        let kv_f32_pin = std::env::var("TEMPURA_CPU_KV_F32").as_deref() == Ok("1");
        let use_f16 = f16c_ok
            && !kv_f32_pin
            && (config.use_f16_kv || config.hidden_act == crate::config::HiddenAct::SquaredRelu);
        let k: Vec<Vec<f32>> = (0..num_cache_layers)
            .map(|l| {
                if use_f16 {
                    Vec::new()
                } else {
                    vec![0.0; slot_size(l)]
                }
            })
            .collect();
        let v: Vec<Vec<f32>> = (0..num_cache_layers)
            .map(|l| {
                if use_f16 {
                    Vec::new()
                } else {
                    vec![0.0; slot_size(l)]
                }
            })
            .collect();
        let k_f16: Vec<Vec<u16>> = (0..num_cache_layers)
            .map(|l| {
                if use_f16 {
                    vec![0u16; slot_size(l)]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let v_f16: Vec<Vec<u16>> = (0..num_cache_layers)
            .map(|l| {
                if use_f16 {
                    vec![0u16; slot_size(l)]
                } else {
                    Vec::new()
                }
            })
            .collect();

        Self {
            k,
            v,
            k_f16,
            v_f16,
            use_f16,
            seq_len: 0,
            position_offset: 0,
            num_layers: num_cache_layers,
            num_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            head_dims,
            max_seq_len: config.max_seq_len,
            compressor: None,
            k_compressed: Vec::new(),
            v_compressed: Vec::new(),
            compressed: false,
        }
    }

    pub fn new_compressed(config: &ModelConfig, compressor: Box<dyn KvCacheCompressor>) -> Self {
        let num_cache_layers = config.kv_cache_slot_count();
        let head_dims = config.kv_cache_head_dims();
        let k: Vec<Vec<f32>> = (0..num_cache_layers).map(|_| Vec::new()).collect();
        let v: Vec<Vec<f32>> = (0..num_cache_layers).map(|_| Vec::new()).collect();
        let k_compressed: Vec<Option<CompressedKV>> = (0..num_cache_layers).map(|_| None).collect();
        let v_compressed: Vec<Option<CompressedKV>> = (0..num_cache_layers).map(|_| None).collect();

        Self {
            k,
            v,
            k_f16: Vec::new(),
            v_f16: Vec::new(),
            use_f16: false,
            seq_len: 0,
            position_offset: 0,
            num_layers: num_cache_layers,
            num_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            head_dims,
            max_seq_len: config.max_seq_len,
            compressor: Some(compressor),
            k_compressed,
            v_compressed,
            compressed: true,
        }
    }

    pub fn is_compressed(&self) -> bool {
        self.compressed
    }

    pub fn append_kv(&mut self, layer: usize, new_k: &[f32], new_v: &[f32], num_new_tokens: usize) {
        let stride = self.num_kv_heads * self.head_dims[layer];
        let src_len = num_new_tokens * stride;

        if self.compressed {
            let compressor = self.compressor.as_ref().unwrap();
            let new_k_data = &new_k[..src_len];
            let new_v_data = &new_v[..src_len];

            if let Some(ref mut existing) = self.k_compressed[layer] {
                compressor.compress_append(existing, new_k_data).unwrap();
            } else {
                self.k_compressed[layer] =
                    Some(compressor.compress(new_k_data, self.head_dim).unwrap());
            }
            if let Some(ref mut existing) = self.v_compressed[layer] {
                compressor.compress_append(existing, new_v_data).unwrap();
            } else {
                self.v_compressed[layer] =
                    Some(compressor.compress(new_v_data, self.head_dim).unwrap());
            }
        } else if self.use_f16 {
            let dst_offset = self.seq_len * stride;
            #[cfg(target_arch = "x86_64")]
            unsafe {
                f32_slice_to_f16(
                    &new_k[..src_len],
                    &mut self.k_f16[layer][dst_offset..dst_offset + src_len],
                );
                f32_slice_to_f16(
                    &new_v[..src_len],
                    &mut self.v_f16[layer][dst_offset..dst_offset + src_len],
                );
            }
        } else {
            let dst_offset = self.seq_len * stride;
            self.k[layer][dst_offset..dst_offset + src_len].copy_from_slice(&new_k[..src_len]);
            self.v[layer][dst_offset..dst_offset + src_len].copy_from_slice(&new_v[..src_len]);
        }
    }

    pub fn advance(&mut self, num_tokens: usize) {
        self.seq_len += num_tokens;
        debug_assert!(tempura_kernel_api::VerifiedKvCache::well_formed(self));
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.position_offset = 0;
        if self.compressed {
            for c in &mut self.k_compressed {
                *c = None;
            }
            for c in &mut self.v_compressed {
                *c = None;
            }
        }
    }

    pub fn is_full(&self) -> bool {
        self.seq_len >= self.max_seq_len
    }

    /// Discard the oldest `keep_from` tokens, keeping tokens `[keep_from..seq_len]`.
    /// Slides KV data left so the kept entries start at slot 0.
    /// Updates `position_offset` so callers know how many tokens were discarded total.
    /// No-op for compressed caches (compressor handles memory separately).
    pub fn shift(&mut self, keep_from: usize) {
        if self.compressed {
            return;
        }
        debug_assert!(keep_from <= self.seq_len);
        let n_keep = self.seq_len - keep_from;

        if self.use_f16 {
            for layer in 0..self.num_layers {
                let stride = self.num_kv_heads * self.head_dims[layer];
                self.k_f16[layer].copy_within(keep_from * stride..(keep_from + n_keep) * stride, 0);
                self.k_f16[layer][n_keep * stride..self.seq_len * stride].fill(0);
                self.v_f16[layer].copy_within(keep_from * stride..(keep_from + n_keep) * stride, 0);
                self.v_f16[layer][n_keep * stride..self.seq_len * stride].fill(0);
            }
        } else {
            for layer in 0..self.num_layers {
                let stride = self.num_kv_heads * self.head_dims[layer];
                self.k[layer].copy_within(keep_from * stride..(keep_from + n_keep) * stride, 0);
                self.k[layer][n_keep * stride..self.seq_len * stride].fill(0.0);
                self.v[layer].copy_within(keep_from * stride..(keep_from + n_keep) * stride, 0);
                self.v[layer][n_keep * stride..self.seq_len * stride].fill(0.0);
            }
        }

        self.position_offset += keep_from as i64;
        self.seq_len = n_keep;
    }

    pub fn k_data_f16(&self, layer: usize, total_len: usize) -> &[u16] {
        let len = total_len * self.num_kv_heads * self.head_dims[layer];
        &self.k_f16[layer][..len]
    }

    pub fn v_data_f16(&self, layer: usize, total_len: usize) -> &[u16] {
        let len = total_len * self.num_kv_heads * self.head_dims[layer];
        &self.v_f16[layer][..len]
    }

    pub fn k_slice(&self, layer: usize) -> &[f32] {
        let len = self.seq_len * self.num_kv_heads * self.head_dims[layer];
        &self.k[layer][..len]
    }

    pub fn v_slice(&self, layer: usize) -> &[f32] {
        let len = self.seq_len * self.num_kv_heads * self.head_dims[layer];
        &self.v[layer][..len]
    }

    pub fn k_data(&self, layer: usize, total_len: usize) -> Cow<'_, [f32]> {
        self.k_data_for_len(layer, total_len)
    }

    pub fn v_data(&self, layer: usize, total_len: usize) -> Cow<'_, [f32]> {
        self.v_data_for_len(layer, total_len)
    }

    /// This layer's KV width (tokens x this = elements; per-layer head
    /// dims make this non-uniform on Gemma-4-class caches).
    pub fn kv_dim_for_layer(&self, layer: usize) -> usize {
        self.num_kv_heads * self.head_dims[layer]
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    fn k_data_for_len(&self, layer: usize, num_tokens: usize) -> Cow<'_, [f32]> {
        if self.compressed {
            match &self.k_compressed[layer] {
                Some(c) => {
                    let compressor = self.compressor.as_ref().unwrap();
                    Cow::Owned(compressor.decompress(c).unwrap())
                }
                None => Cow::Owned(vec![
                    0.0f32;
                    num_tokens * self.num_kv_heads * self.head_dims[layer]
                ]),
            }
        } else if self.use_f16 {
            let len = num_tokens * self.num_kv_heads * self.head_dims[layer];
            let mut out = vec![0.0f32; len];
            #[cfg(target_arch = "x86_64")]
            unsafe {
                f16_slice_to_f32(&self.k_f16[layer][..len], &mut out);
            }
            Cow::Owned(out)
        } else {
            let len = num_tokens * self.num_kv_heads * self.head_dims[layer];
            Cow::Borrowed(&self.k[layer][..len])
        }
    }

    fn v_data_for_len(&self, layer: usize, num_tokens: usize) -> Cow<'_, [f32]> {
        if self.compressed {
            match &self.v_compressed[layer] {
                Some(c) => {
                    let compressor = self.compressor.as_ref().unwrap();
                    Cow::Owned(compressor.decompress(c).unwrap())
                }
                None => Cow::Owned(vec![
                    0.0f32;
                    num_tokens * self.num_kv_heads * self.head_dims[layer]
                ]),
            }
        } else if self.use_f16 {
            let len = num_tokens * self.num_kv_heads * self.head_dims[layer];
            let mut out = vec![0.0f32; len];
            #[cfg(target_arch = "x86_64")]
            unsafe {
                f16_slice_to_f32(&self.v_f16[layer][..len], &mut out);
            }
            Cow::Owned(out)
        } else {
            let len = num_tokens * self.num_kv_heads * self.head_dims[layer];
            Cow::Borrowed(&self.v[layer][..len])
        }
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Serving prefix-cache reseed (CPU twin of
    /// `CutileKvCache::reseed_prefix`): write a cached per-layer KV
    /// snapshot (`tokens` tokens) into this cache, leaving exactly the
    /// state a full prefill of those tokens would have.  f16 storage
    /// converts through the same RNE helper the prefill append uses, and
    /// raw f16/e4m3 snapshots decode to f32 values that re-encode to the
    /// SAME bits, so a pool-dtype snapshot round-trips bit-identically.
    /// Returns false (cache untouched) on shape mismatch or compressed
    /// storage (recompressing a decompressed snapshot is not guaranteed
    /// lossless).
    pub fn reseed_prefix(
        &mut self,
        k_data: &[std::sync::Arc<KvSnapshot>],
        v_data: &[std::sync::Arc<KvSnapshot>],
        tokens: usize,
    ) -> bool {
        if tokens == 0
            || self.compressed
            || k_data.len() != self.num_layers
            || v_data.len() != self.num_layers
        {
            return false;
        }
        for layer in 0..self.num_layers {
            let elems = tokens * self.num_kv_heads * self.head_dims[layer];
            if k_data[layer].len() < elems || v_data[layer].len() < elems {
                return false;
            }
        }
        let mut k_scratch = Vec::new();
        let mut v_scratch = Vec::new();
        for layer in 0..self.num_layers {
            let elems = tokens * self.num_kv_heads * self.head_dims[layer];
            self.append_kv(
                layer,
                &k_data[layer].read_f32(&mut k_scratch)[..elems],
                &v_data[layer].read_f32(&mut v_scratch)[..elems],
                tokens,
            );
        }
        self.advance(tokens);
        true
    }

    pub fn remaining_capacity(&self) -> usize {
        self.max_seq_len - self.seq_len
    }

    pub fn rollback(&mut self, new_seq_len: usize) {
        assert!(new_seq_len <= self.seq_len);
        if self.compressed {
            if new_seq_len == 0 {
                for c in &mut self.k_compressed {
                    *c = None;
                }
                for c in &mut self.v_compressed {
                    *c = None;
                }
            } else if new_seq_len < self.seq_len {
                let compressor = self.compressor.as_ref().unwrap();
                let stride = self.num_kv_heads * self.head_dim;
                let truncated_len = new_seq_len * stride;
                for layer in 0..self.num_layers {
                    if let Some(ref existing) = self.k_compressed[layer] {
                        let full = compressor.decompress(existing).unwrap();
                        self.k_compressed[layer] = Some(
                            compressor
                                .compress(&full[..truncated_len], self.head_dim)
                                .unwrap(),
                        );
                    }
                    if let Some(ref existing) = self.v_compressed[layer] {
                        let full = compressor.decompress(existing).unwrap();
                        self.v_compressed[layer] = Some(
                            compressor
                                .compress(&full[..truncated_len], self.head_dim)
                                .unwrap(),
                        );
                    }
                }
            }
        }
        self.seq_len = new_seq_len;
    }

    pub fn to_transfer(&self) -> KvCacheTransfer {
        // f16 (and compressed) caches up-convert losslessly; the wire format
        // is f32 and from_transfer re-encodes into whatever the receiving
        // config selects.
        let k_data: Vec<Vec<f32>> = (0..self.num_layers)
            .map(|layer| self.k_data_for_len(layer, self.seq_len).into_owned())
            .collect();
        let v_data: Vec<Vec<f32>> = (0..self.num_layers)
            .map(|layer| self.v_data_for_len(layer, self.seq_len).into_owned())
            .collect();
        KvCacheTransfer {
            k_data,
            v_data,
            seq_len: self.seq_len,
            num_layers: self.num_layers,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
        }
    }

    pub fn from_transfer(transfer: KvCacheTransfer, config: &ModelConfig) -> Self {
        let mut cache = Self::new(config);
        for (layer, (k, v)) in transfer
            .k_data
            .iter()
            .zip(transfer.v_data.iter())
            .enumerate()
        {
            cache.append_kv(layer, k, v, transfer.seq_len);
        }
        cache.advance(transfer.seq_len);
        cache
    }
}

impl tempura_kernel_api::VerifiedKvCache for KvCache {
    fn seq_len(&self) -> usize {
        self.seq_len
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }
    fn head_dim(&self) -> usize {
        self.head_dim
    }
}

// Verus deductive proofs for KvCache struct invariants.
// Under normal `cargo build`, the verus!{} block compiles to nothing (ghost erasure).
// Under `verus`, these proofs are checked for ALL possible inputs.
// Canonical verification runs against verus-verified/ crate; these inline specs
// serve as documentation and compile-time syntax checking.
use vstd::prelude::*;

verus! {

pub open spec fn kv_cache_well_formed(
    seq_len: nat, max_seq_len: nat, num_kv_heads: nat, head_dim: nat,
) -> bool {
    &&& seq_len <= max_seq_len
    &&& num_kv_heads >= 1
    &&& head_dim >= 1
    &&& max_seq_len >= 1
}

proof fn kv_advance_preserves_well_formed(
    seq_len: nat, max_seq_len: nat, num_kv_heads: nat, head_dim: nat, n: nat,
)
    requires
        kv_cache_well_formed(seq_len, max_seq_len, num_kv_heads, head_dim),
        n >= 1,
        seq_len + n <= max_seq_len,
    ensures
        kv_cache_well_formed(seq_len + n, max_seq_len, num_kv_heads, head_dim),
{
}

proof fn kv_reset_preserves_well_formed(
    max_seq_len: nat, num_kv_heads: nat, head_dim: nat,
)
    requires
        num_kv_heads >= 1, head_dim >= 1, max_seq_len >= 1,
    ensures
        kv_cache_well_formed(0, max_seq_len, num_kv_heads, head_dim),
{
}

proof fn kv_append_offsets_safe(
    seq_len: nat, max_seq_len: nat, num_kv_heads: nat, head_dim: nat, n: nat,
)
    requires
        kv_cache_well_formed(seq_len, max_seq_len, num_kv_heads, head_dim),
        n >= 1,
        seq_len + n <= max_seq_len,
    ensures ({
        let stride = num_kv_heads * head_dim;
        let dst = seq_len * stride;
        let src = n * stride;
        dst + src <= max_seq_len * stride
    }),
{
    assert((seq_len + n) * (num_kv_heads * head_dim)
        <= max_seq_len * (num_kv_heads * head_dim))
        by (nonlinear_arith)
        requires seq_len + n <= max_seq_len;
    assert(seq_len * (num_kv_heads * head_dim) + n * (num_kv_heads * head_dim)
        == (seq_len + n) * (num_kv_heads * head_dim))
        by (nonlinear_arith);
}

} // verus!

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KvCacheTransfer {
    pub k_data: Vec<Vec<f32>>,
    pub v_data: Vec<Vec<f32>>,
    pub seq_len: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

#[derive(Debug)]
pub enum PoolError {
    NoFreeSlots,
}

impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PoolError::NoFreeSlots => write!(f, "no free KV cache slots available"),
        }
    }
}

impl std::error::Error for PoolError {}

pub struct KvCachePool {
    free: Vec<KvCache>,
    config: ModelConfig,
    num_slots: usize,
}

impl KvCachePool {
    pub fn new(config: &ModelConfig, num_slots: usize) -> Self {
        let free = (0..num_slots).map(|_| KvCache::new(config)).collect();
        Self {
            free,
            config: config.clone(),
            num_slots,
        }
    }

    pub fn acquire(&mut self) -> Result<KvCache, PoolError> {
        self.free.pop().ok_or(PoolError::NoFreeSlots)
    }

    pub fn release(&mut self, mut cache: KvCache) {
        cache.reset();
        self.free.push(cache);
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn available(&self) -> usize {
        self.free.len()
    }

    pub fn in_use(&self) -> usize {
        self.num_slots - self.free.len()
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
}

/// A cached per-layer KV snapshot in the POOL'S OWN dtype (raw bits for
/// f16/e4m3 pools, f32 for f32 pools).  Raw-bit storage halves both the
/// D2H bytes and the DRAM footprint for the default f16 serving pool and
/// is lossless by construction: an f16 pool's values routed
/// f16 bits -> f32 -> RNE f16 re-encode return to the SAME bits (and
/// likewise for e4m3, pinned by the kernels round-trip tests), so a
/// reseed from a raw snapshot reproduces the original prefill's KV
/// bit-for-bit.  f32 pools keep f32 -- RNE-downcycling arbitrary f32 KV
/// would NOT round-trip, and warm-vs-cold equivalence is the hard gate.
#[derive(PartialEq, Debug)]
pub enum KvSnapshot {
    F32(Vec<f32>),
    F16(Vec<u16>),
    E4m3(Vec<u8>),
}

impl KvSnapshot {
    /// Number of KV elements held (token-major flat layout, any dtype).
    pub fn len(&self) -> usize {
        match self {
            KvSnapshot::F32(v) => v.len(),
            KvSnapshot::F16(v) => v.len(),
            KvSnapshot::E4m3(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// f32 view of the snapshot -- borrowed for the f32 arm, converted
    /// through the exact shared helpers otherwise (identity values for
    /// raw-bit arms).  `scratch` is reused across layers by callers.
    pub fn read_f32<'s>(&'s self, scratch: &'s mut Vec<f32>) -> &'s [f32] {
        match self {
            KvSnapshot::F32(v) => v.as_slice(),
            KvSnapshot::F16(v) => {
                scratch.resize(v.len(), 0.0);
                f16_bits_to_f32_slice(v, scratch);
                scratch.as_slice()
            }
            KvSnapshot::E4m3(v) => {
                scratch.clear();
                scratch.extend(
                    v.iter()
                        .map(|&b| tempura_kernels::e4m3::e4m3_bits_to_f32(b)),
                );
                scratch.as_slice()
            }
        }
    }

    /// f16 raw-bits arm from an f32 source (the SYNC store fallback for
    /// an f16 pool: values the pool produced came from f16 bits, so the
    /// RNE re-encode is the identity).
    pub fn from_f32_as_f16(src: &[f32]) -> Self {
        let mut bits = vec![0u16; src.len()];
        f32_slice_to_f16_bits(src, &mut bits);
        KvSnapshot::F16(bits)
    }

    /// e4m3 raw-bits arm from an f32 source (same identity argument).
    pub fn from_f32_as_e4m3(src: &[f32]) -> Self {
        KvSnapshot::E4m3(
            src.iter()
                .map(|&x| tempura_kernels::e4m3::f32_to_e4m3_bits(x))
                .collect(),
        )
    }

    pub fn from_f32(src: &[f32]) -> Self {
        KvSnapshot::F32(src.to_vec())
    }

    /// An empty snapshot of the same variant (the block-granular
    /// reassembly destination allocator).
    pub fn empty_like(&self) -> Self {
        match self {
            KvSnapshot::F32(_) => KvSnapshot::F32(Vec::new()),
            KvSnapshot::F16(_) => KvSnapshot::F16(Vec::new()),
            KvSnapshot::E4m3(_) => KvSnapshot::E4m3(Vec::new()),
        }
    }

    /// Append `self`'s raw elements onto `dst` (both must carry the
    /// same variant).  The block-granular reassembly: a pure
    /// bit-concatenation of pool-dtype rows, no value conversion --
    /// returns false (caller degrades to a miss) on variant mismatch.
    pub fn push_into(&self, dst: &mut KvSnapshot) -> bool {
        match (self, dst) {
            (KvSnapshot::F32(s), KvSnapshot::F32(d)) => {
                d.extend_from_slice(s);
                true
            }
            (KvSnapshot::F16(s), KvSnapshot::F16(d)) => {
                d.extend_from_slice(s);
                true
            }
            (KvSnapshot::E4m3(s), KvSnapshot::E4m3(d)) => {
                d.extend_from_slice(s);
                true
            }
            _ => false,
        }
    }

    /// Raw-bit sub-slice `[off_elems .. off_elems + n_elems)` as its own
    /// snapshot (the async block store's per-block split).  None when
    /// the range is out of bounds.
    pub fn slice_bits(&self, off_elems: usize, n_elems: usize) -> Option<KvSnapshot> {
        let end = off_elems.checked_add(n_elems)?;
        match self {
            KvSnapshot::F32(v) => v.get(off_elems..end).map(|s| KvSnapshot::F32(s.to_vec())),
            KvSnapshot::F16(v) => v.get(off_elems..end).map(|s| KvSnapshot::F16(s.to_vec())),
            KvSnapshot::E4m3(v) => v.get(off_elems..end).map(|s| KvSnapshot::E4m3(s.to_vec())),
        }
    }
}

struct PrefixEntry {
    token_ids: Vec<u32>,
    /// Arc'd per-layer KV snapshots: a probe hands out cheap Arc clones
    /// -- a deep copy of a long prompt's KV (tens to hundreds of MB) on
    /// the admission/TTFT path was a measured p95 regression.
    k_data: Vec<std::sync::Arc<KvSnapshot>>,
    v_data: Vec<std::sync::Arc<KvSnapshot>>,
    seq_len: usize,
    ref_count: usize,
    last_used: u64,
}

pub struct PrefixCacheTable {
    entries: HashMap<u64, PrefixEntry>,
    max_entries: usize,
    /// DRAM budget for cached KV tokens (sum of entry seq_lens).  The
    /// serving prefix cache holds full f32 KV copies in host memory;
    /// without a byte-class budget the entry-count cap alone lets a
    /// handful of long prompts hold unbounded DRAM.
    max_total_tokens: usize,
    cached_tokens: usize,
    tick: u64,
    hits: u64,
    tokens_saved: u64,
}

/// Default serving budget: 8192 cached tokens (~2 GiB f32 KV for an
/// 8B GQA model at 256 KiB/token).  TEMPURA_PREFIX_CACHE_MAX_TOKENS
/// overrides.
pub const DEFAULT_PREFIX_CACHE_MAX_TOKENS: usize = 8192;

impl PrefixCacheTable {
    pub fn new(max_entries: usize) -> Self {
        Self::with_budget(max_entries, DEFAULT_PREFIX_CACHE_MAX_TOKENS)
    }

    pub fn with_budget(max_entries: usize, max_total_tokens: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries,
            max_total_tokens,
            cached_tokens: 0,
            tick: 0,
            hits: 0,
            tokens_saved: 0,
        }
    }

    fn hash_tokens(token_ids: &[u32], salt: Option<&str>) -> u64 {
        let mut hasher = DefaultHasher::new();
        if let Some(s) = salt {
            s.hash(&mut hasher);
        }
        token_ids.hash(&mut hasher);
        hasher.finish()
    }

    pub fn probe(&mut self, token_ids: &[u32]) -> Option<PrefixMatch> {
        self.probe_with_salt(token_ids, None)
    }

    pub fn probe_with_salt(
        &mut self,
        token_ids: &[u32],
        salt: Option<&str>,
    ) -> Option<PrefixMatch> {
        self.probe_impl(token_ids, salt, true)
    }

    /// Advisory probe for the serving reuse path: identical matching to
    /// [`Self::probe_with_salt`] but WITHOUT the ref_count pin -- a hit
    /// here must never make an entry un-evictable (serving reuse is
    /// best-effort; a subsequent miss simply re-prefills).
    pub fn probe_for_reuse(
        &mut self,
        token_ids: &[u32],
        salt: Option<&str>,
    ) -> Option<PrefixMatch> {
        self.probe_impl(token_ids, salt, false)
    }

    fn probe_impl(
        &mut self,
        token_ids: &[u32],
        salt: Option<&str>,
        pin: bool,
    ) -> Option<PrefixMatch> {
        self.tick += 1;

        for len in (1..=token_ids.len()).rev() {
            let prefix = &token_ids[..len];
            let hash = Self::hash_tokens(prefix, salt);
            if let Some(entry) = self.entries.get_mut(&hash) {
                if entry.token_ids == prefix {
                    entry.last_used = self.tick;
                    if pin {
                        entry.ref_count += 1;
                    }
                    self.hits += 1;
                    self.tokens_saved += len as u64;
                    return Some(PrefixMatch {
                        matched_len: entry.seq_len,
                        k_data: entry.k_data.clone(),
                        v_data: entry.v_data.clone(),
                    });
                }
            }
        }
        None
    }

    pub fn store(&mut self, token_ids: &[u32], cache: &KvCache) {
        self.store_with_salt(token_ids, cache, None);
    }

    pub fn store_with_salt(&mut self, token_ids: &[u32], cache: &KvCache, salt: Option<&str>) {
        if token_ids.is_empty() || cache.seq_len == 0 {
            return;
        }
        let k_data: Vec<std::sync::Arc<KvSnapshot>> = (0..cache.num_layers)
            .map(|layer| {
                std::sync::Arc::new(KvSnapshot::from_f32(&cache.k_data(layer, cache.seq_len)))
            })
            .collect();
        let v_data: Vec<std::sync::Arc<KvSnapshot>> = (0..cache.num_layers)
            .map(|layer| {
                std::sync::Arc::new(KvSnapshot::from_f32(&cache.v_data(layer, cache.seq_len)))
            })
            .collect();
        self.store_kv_with_salt(token_ids, salt, k_data, v_data, cache.seq_len);
    }

    /// Store an already-extracted per-layer KV snapshot (the serving GPU
    /// path: the pooled run's host mirror slices, in the pool's own
    /// dtype).  `seq_len` must equal `token_ids.len()` (the prompt's own
    /// KV, before any decode).
    pub fn store_kv_with_salt(
        &mut self,
        token_ids: &[u32],
        salt: Option<&str>,
        k_data: Vec<std::sync::Arc<KvSnapshot>>,
        v_data: Vec<std::sync::Arc<KvSnapshot>>,
        seq_len: usize,
    ) {
        if token_ids.is_empty() || seq_len == 0 || token_ids.len() != seq_len {
            return;
        }
        self.tick += 1;

        // Budget-aware LRU eviction: the entry-count cap AND the DRAM
        // token budget must both hold before the insert.  Replacing an
        // existing identical-prefix entry refunds its tokens first.
        let hash = Self::hash_tokens(token_ids, salt);
        if let Some(old) = self.entries.remove(&hash) {
            self.cached_tokens -= old.seq_len;
        }
        while self.entries.len() >= self.max_entries
            || self.cached_tokens + seq_len > self.max_total_tokens
        {
            if !self.evict_lru() {
                // Nothing evictable (everything pinned) or the entry
                // alone busts the budget -- refuse the store rather than
                // exceed the cap.
                return;
            }
        }

        self.cached_tokens += seq_len;
        self.entries.insert(
            hash,
            PrefixEntry {
                token_ids: token_ids.to_vec(),
                k_data,
                v_data,
                seq_len,
                ref_count: 0,
                last_used: self.tick,
            },
        );
    }

    /// Admission forecast for [`Self::store_kv_with_salt`]: whether an
    /// insert of `seq_len` tokens would actually SURVIVE -- enough
    /// budget/entry headroom exists after (simulated) LRU eviction, OR
    /// an identical entry already exists (a same-size replacement is
    /// pure churn: the snapshot work would be wasted).  The serving
    /// store consults this BEFORE copying any KV (a snapshot whose
    /// entry is refused or immediately evicted is ~100 MB of wasted
    /// host writes -- the wikitext control's residual tax).
    pub fn would_accept(&self, seq_len: usize, token_ids: &[u32], salt: Option<&str>) -> bool {
        if token_ids.is_empty() || seq_len == 0 || token_ids.len() != seq_len {
            return false;
        }
        let hash = Self::hash_tokens(token_ids, salt);
        if let Some(e) = self.entries.get(&hash) {
            return e.seq_len != seq_len;
        }
        if self.entries.len() < self.max_entries
            && self.cached_tokens + seq_len <= self.max_total_tokens
        {
            return true;
        }
        // Simulate the store's LRU eviction without mutating: any
        // ref_count==0 entry may go (serving reuse never pins), oldest
        // first, freeing its real token footprint.
        let mut tokens = self.cached_tokens;
        let mut count = self.entries.len();
        let mut lv: Vec<(u64, usize)> = self
            .entries
            .values()
            .filter(|e| e.ref_count == 0)
            .map(|e| (e.last_used, e.seq_len))
            .collect();
        lv.sort_unstable();
        for (_, freed) in lv {
            if count < self.max_entries && tokens + seq_len <= self.max_total_tokens {
                return true;
            }
            count -= 1;
            tokens = tokens.saturating_sub(freed);
        }
        count < self.max_entries && tokens + seq_len <= self.max_total_tokens
    }

    pub fn release(&mut self, token_ids: &[u32]) {
        self.release_with_salt(token_ids, None);
    }

    pub fn release_with_salt(&mut self, token_ids: &[u32], salt: Option<&str>) {
        let hash = Self::hash_tokens(token_ids, salt);
        if let Some(entry) = self.entries.get_mut(&hash) {
            entry.ref_count = entry.ref_count.saturating_sub(1);
        }
    }

    fn evict_lru(&mut self) -> bool {
        let evict_key = self
            .entries
            .iter()
            .filter(|(_, e)| e.ref_count == 0)
            .min_by_key(|(_, e)| e.last_used)
            .map(|(&k, _)| k);

        if let Some(key) = evict_key {
            if let Some(entry) = self.entries.remove(&key) {
                self.cached_tokens -= entry.seq_len;
            }
            true
        } else {
            false
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total KV tokens currently held (the DRAM budget's live figure).
    pub fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }

    pub fn max_total_tokens(&self) -> usize {
        self.max_total_tokens
    }

    pub fn hit_count(&self) -> u64 {
        self.hits
    }

    pub fn tokens_saved(&self) -> u64 {
        self.tokens_saved
    }
}

impl tempura_kernel_api::VerifiedPrefixCache for PrefixCacheTable {
    fn num_entries(&self) -> usize {
        self.entries.len()
    }
    fn max_entries(&self) -> usize {
        self.max_entries
    }
    fn tick(&self) -> u64 {
        self.tick
    }
}

pub struct PrefixMatch {
    pub matched_len: usize,
    pub k_data: Vec<std::sync::Arc<KvSnapshot>>,
    pub v_data: Vec<std::sync::Arc<KvSnapshot>>,
}

impl PrefixMatch {
    pub fn populate_cache(&self, cache: &mut KvCache) {
        let mut k_scratch = Vec::new();
        let mut v_scratch = Vec::new();
        for (layer, (k, v)) in self.k_data.iter().zip(self.v_data.iter()).enumerate() {
            cache.append_kv(
                layer,
                k.read_f32(&mut k_scratch),
                v.read_f32(&mut v_scratch),
                self.matched_len,
            );
        }
        cache.advance(self.matched_len);
    }
}

pub type SharedPrefixCache = Arc<Mutex<PrefixCacheTable>>;

pub fn new_shared_prefix_cache(max_entries: usize) -> SharedPrefixCache {
    Arc::new(Mutex::new(PrefixCacheTable::new(max_entries)))
}

pub fn new_shared_prefix_cache_with_budget(
    max_entries: usize,
    max_total_tokens: usize,
) -> SharedPrefixCache {
    Arc::new(Mutex::new(PrefixCacheTable::with_budget(
        max_entries,
        max_total_tokens,
    )))
}

// -- Paged KV Cache ---------------------------------------------------------

pub const DEFAULT_BLOCK_SIZE: usize = 16;

pub struct PageAllocator {
    free_pages: Vec<usize>,
    total_pages: usize,
}

impl PageAllocator {
    pub fn new(total_pages: usize) -> Self {
        let free_pages = (0..total_pages).rev().collect();
        Self {
            free_pages,
            total_pages,
        }
    }

    pub fn allocate(&mut self) -> Option<usize> {
        self.free_pages.pop()
    }

    pub fn free(&mut self, page_id: usize) {
        self.free_pages.push(page_id);
    }

    pub fn available(&self) -> usize {
        self.free_pages.len()
    }

    pub fn in_use(&self) -> usize {
        self.total_pages - self.free_pages.len()
    }

    pub fn total(&self) -> usize {
        self.total_pages
    }
}

impl tempura_kernel_api::VerifiedPageAllocator for PageAllocator {
    fn available(&self) -> usize {
        self.free_pages.len()
    }
    fn total(&self) -> usize {
        self.total_pages
    }
}

verus! {

proof fn page_allocator_conservation(free_count: nat, total_pages: nat)
    requires free_count <= total_pages,
    ensures free_count + (total_pages - free_count) == total_pages,
{
}

proof fn page_allocate_preserves(free_count: nat, total_pages: nat)
    requires free_count <= total_pages, free_count >= 1,
    ensures ({
        let new_free = (free_count - 1) as nat;
        &&& new_free <= total_pages
        &&& new_free + (total_pages - new_free) == total_pages
    }),
{
}

proof fn page_free_preserves(free_count: nat, total_pages: nat)
    requires free_count < total_pages,
    ensures ({
        let new_free = free_count + 1;
        &&& new_free <= total_pages
        &&& new_free + (total_pages - new_free) == total_pages
    }),
{
}

} // verus!

pub struct BlockTable {
    table: Vec<u32>,
    num_blocks: usize,
}

impl BlockTable {
    pub fn new(max_blocks: usize) -> Self {
        Self {
            table: vec![u32::MAX; max_blocks],
            num_blocks: 0,
        }
    }

    pub fn set_block(&mut self, logical_idx: usize, physical_page: usize) {
        self.table[logical_idx] = physical_page as u32;
        if logical_idx >= self.num_blocks {
            self.num_blocks = logical_idx + 1;
        }
    }

    pub fn get_block(&self, logical_idx: usize) -> Option<usize> {
        if logical_idx < self.num_blocks && self.table[logical_idx] != u32::MAX {
            Some(self.table[logical_idx] as usize)
        } else {
            None
        }
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.table[..self.num_blocks]
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn max_blocks(&self) -> usize {
        self.table.len()
    }

    pub fn clear(&mut self) -> Vec<usize> {
        let pages: Vec<usize> = self.table[..self.num_blocks]
            .iter()
            .filter(|&&p| p != u32::MAX)
            .map(|&p| p as usize)
            .collect();
        self.table.fill(u32::MAX);
        self.num_blocks = 0;
        pages
    }

    pub fn clone_from_cow(&self) -> Self {
        Self {
            table: self.table.clone(),
            num_blocks: self.num_blocks,
        }
    }
}

impl tempura_kernel_api::VerifiedBlockTable for BlockTable {
    fn num_blocks(&self) -> usize {
        self.num_blocks
    }
    fn max_blocks(&self) -> usize {
        self.table.len()
    }
}

verus! {

proof fn block_table_set_monotone(num_blocks: nat, max_blocks: nat, idx: nat)
    requires num_blocks <= max_blocks, idx < max_blocks,
    ensures ({
        let new_nb = if idx >= num_blocks { idx + 1 } else { num_blocks };
        &&& new_nb <= max_blocks
        &&& new_nb >= num_blocks
        &&& idx < new_nb
    }),
{
}

proof fn block_table_clear_valid(num_blocks: nat, max_blocks: nat)
    requires num_blocks <= max_blocks,
    ensures 0nat <= max_blocks,
{
}

} // verus!

pub struct PagedKvCache {
    k_pages: Vec<Vec<f32>>,
    v_pages: Vec<Vec<f32>>,
    block_tables: Vec<BlockTable>,
    allocator: PageAllocator,
    pub seq_len: usize,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    page_stride: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HydrateError {
    #[error("out of KV cache pages")]
    OutOfPages,
    #[error("hydrated block shape mismatch")]
    BadShape,
}

impl PagedKvCache {
    pub fn new(config: &crate::config::ModelConfig, total_pages: usize, block_size: usize) -> Self {
        Self::with_dims(
            config.num_attention_layers(),
            config.num_kv_heads,
            config.head_dim,
            block_size,
            total_pages,
            config.max_seq_len,
        )
    }

    /// Dimensional constructor (the Kani-friendly core: no ModelConfig).
    pub fn with_dims(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        total_pages: usize,
        max_seq_len: usize,
    ) -> Self {
        let page_stride = block_size * num_kv_heads * head_dim;
        let k_pages = (0..num_layers)
            .map(|_| vec![0.0f32; total_pages * page_stride])
            .collect();
        let v_pages = (0..num_layers)
            .map(|_| vec![0.0f32; total_pages * page_stride])
            .collect();
        let max_blocks = max_seq_len.div_ceil(block_size);
        let block_tables = (0..num_layers)
            .map(|_| BlockTable::new(max_blocks))
            .collect();

        Self {
            k_pages,
            v_pages,
            block_tables,
            allocator: PageAllocator::new(total_pages),
            seq_len: 0,
            num_layers,
            num_kv_heads,
            head_dim,
            block_size,
            page_stride,
        }
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn page_stride(&self) -> usize {
        self.page_stride
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn allocator(&self) -> &PageAllocator {
        &self.allocator
    }

    fn ensure_blocks_for(&mut self, layer: usize, needed_tokens: usize) {
        let needed_blocks = needed_tokens.div_ceil(self.block_size);
        let bt = &mut self.block_tables[layer];
        let current_blocks = bt.num_blocks();
        for _ in current_blocks..needed_blocks {
            let page_id = self.allocator.allocate().expect("out of KV cache pages");
            let idx = bt.num_blocks();
            bt.set_block(idx, page_id);
        }
    }

    pub fn append_kv(&mut self, layer: usize, new_k: &[f32], new_v: &[f32], num_new_tokens: usize) {
        let stride = self.num_kv_heads * self.head_dim;
        let total_after = self.seq_len + num_new_tokens;
        self.ensure_blocks_for(layer, total_after);

        for t in 0..num_new_tokens {
            let global_pos = self.seq_len + t;
            let block_idx = global_pos / self.block_size;
            let block_offset = global_pos % self.block_size;
            let phys_page = self.block_tables[layer].get_block(block_idx).unwrap();
            let page_base = phys_page * self.page_stride + block_offset * stride;
            let src_base = t * stride;

            self.k_pages[layer][page_base..page_base + stride]
                .copy_from_slice(&new_k[src_base..src_base + stride]);
            self.v_pages[layer][page_base..page_base + stride]
                .copy_from_slice(&new_v[src_base..src_base + stride]);
        }
    }

    pub fn advance(&mut self, num_tokens: usize) {
        self.seq_len += num_tokens;
    }

    /// Land one transferred logical block: allocate a fresh physical page,
    /// copy its K/V rows, set the block-table entry. Blocks may land in ANY
    /// order — the block table is the out-of-order absorption point — and
    /// each distinct logical block must land exactly once (the caller's
    /// assembler dedups; a repeat call would orphan the previously allocated
    /// physical page).
    pub fn hydrate_block(
        &mut self,
        layer: usize,
        logical_block: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), HydrateError> {
        let stride = self.num_kv_heads * self.head_dim;
        if layer >= self.num_layers
            || logical_block >= self.block_tables[layer].max_blocks()
            || k.len() != v.len()
            || !k.len().is_multiple_of(stride)
            || k.len() > self.page_stride
        {
            return Err(HydrateError::BadShape);
        }
        let phys = self.allocator.allocate().ok_or(HydrateError::OutOfPages)?;
        let base = phys * self.page_stride;
        self.k_pages[layer][base..base + k.len()].copy_from_slice(k);
        self.v_pages[layer][base..base + v.len()].copy_from_slice(v);
        self.block_tables[layer].set_block(logical_block, phys);
        Ok(())
    }

    pub fn reset(&mut self) {
        for layer in 0..self.num_layers {
            let pages = self.block_tables[layer].clear();
            for p in pages {
                self.allocator.free(p);
            }
        }
        self.seq_len = 0;
    }

    pub fn k_pages(&self, layer: usize) -> &[f32] {
        &self.k_pages[layer]
    }

    pub fn v_pages(&self, layer: usize) -> &[f32] {
        &self.v_pages[layer]
    }

    /// Mutable page access (the SWA-window poison tests; no production
    /// writer -- the append path is the only mutator).
    pub fn k_pages_mut(&mut self, layer: usize) -> &mut [f32] {
        &mut self.k_pages[layer]
    }

    /// Mutable page access (the SWA-window poison tests; no production
    /// writer -- the append path is the only mutator).
    pub fn v_pages_mut(&mut self, layer: usize) -> &mut [f32] {
        &mut self.v_pages[layer]
    }

    pub fn block_table(&self, layer: usize) -> &BlockTable {
        &self.block_tables[layer]
    }

    pub fn k_contiguous(&self, layer: usize, kv_len: usize) -> Vec<f32> {
        let stride = self.num_kv_heads * self.head_dim;
        let mut out = vec![0.0f32; kv_len * stride];
        for pos in 0..kv_len {
            let block_idx = pos / self.block_size;
            let block_offset = pos % self.block_size;
            let phys_page = self.block_tables[layer].get_block(block_idx).unwrap();
            let page_base = phys_page * self.page_stride + block_offset * stride;
            let dst = pos * stride;
            out[dst..dst + stride]
                .copy_from_slice(&self.k_pages[layer][page_base..page_base + stride]);
        }
        out
    }

    pub fn v_contiguous(&self, layer: usize, kv_len: usize) -> Vec<f32> {
        let stride = self.num_kv_heads * self.head_dim;
        let mut out = vec![0.0f32; kv_len * stride];
        for pos in 0..kv_len {
            let block_idx = pos / self.block_size;
            let block_offset = pos % self.block_size;
            let phys_page = self.block_tables[layer].get_block(block_idx).unwrap();
            let page_base = phys_page * self.page_stride + block_offset * stride;
            let dst = pos * stride;
            out[dst..dst + stride]
                .copy_from_slice(&self.v_pages[layer][page_base..page_base + stride]);
        }
        out
    }

    pub fn remaining_pages(&self) -> usize {
        self.allocator.available()
    }

    pub fn waste_ratio(&self) -> f64 {
        if self.seq_len == 0 {
            return 0.0;
        }
        let needed_blocks = self.seq_len.div_ceil(self.block_size);
        let allocated_tokens = needed_blocks * self.block_size;
        let wasted = allocated_tokens - self.seq_len;
        wasted as f64 / allocated_tokens as f64
    }
}

// -- FP8 E4M3 KV Cache ------------------------------------------------------

fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    let abs = x.abs();

    if abs == 0.0 {
        return sign;
    }
    if abs.is_nan() || abs.is_infinite() {
        return sign | 0x7E; // max finite E4M3 = 448
    }
    // E4M3 (OCP E4M3FN): bias=7; exp=15 is a VALID finite binade
    // ([256, 448], only exp=15+frac=7 = 0x7F is NaN); max finite =
    // 2^8 * 1.75 = 448 = 0x7E. min normal = 2^(-6) = 0.015625, min
    // subnormal = 2^(-9) = 0.001953125. The >= 448 clamp below means
    // every value reaching the exponent logic sits inside exp 15.
    if abs >= 448.0 {
        return sign | 0x7E; // clamp to max
    }
    if abs < 0.001953125 {
        return sign; // underflow to zero
    }

    // Normal encoding: find biased exponent
    let bits = abs.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF) as i32;
    let f32_frac = bits & 0x7FFFFF;

    let e4m3_exp = f32_exp - 127 + 7;
    if e4m3_exp <= 0 {
        return sign;
    }
    // e4m3_exp <= 15 here (abs < 448); exp 15 encodes the top binade
    // exactly like the shared tempura_kernels::e4m3 helper (issue #41:
    // this used to reject exp > 14, collapsing the whole [248, 448]
    // range to +-448 -- worst rel err 0.806 at x=248).
    if e4m3_exp > 15 {
        return sign | 0x7E;
    }

    // Round mantissa: f32 has 23 bits, E4M3 has 3 bits, drop 20 with rounding
    let mantissa = ((f32_frac + (1 << 19)) >> 20) as u8;
    if mantissa >= 8 {
        // Mantissa overflow -> increment exponent (the [248, 256) carry
        // strip lands on 256.0 = exp15/frac0, NOT saturation)
        let new_exp = e4m3_exp + 1;
        if new_exp > 15 {
            return sign | 0x7E;
        }
        return sign | ((new_exp as u8) << 3);
    }

    sign | ((e4m3_exp as u8) << 3) | mantissa
}

fn fp8_e4m3_to_f32(x: u8) -> f32 {
    let sign = ((x >> 7) & 1) as u32;
    let exp = ((x >> 3) & 0xF) as u32;
    let frac = (x & 0x7) as u32;

    if exp == 0 && frac == 0 {
        return f32::from_bits(sign << 31);
    }
    // E4M3: no infinity representation, exp=15 with frac=7 is NaN, rest are finite
    if exp == 15 && frac == 7 {
        return f32::NAN;
    }

    if exp == 0 {
        // Subnormal: value = (-1)^sign * 2^(-6) * (frac/8)
        let val = (frac as f32) * (1.0 / 8.0) * (1.0 / 64.0); // 2^(-6) * frac/8
        return if sign == 1 { -val } else { val };
    }

    // Normal: value = (-1)^sign * 2^(exp-7) * (1 + frac/8)
    let f32_exp = (exp as i32 - 7 + 127) as u32;
    f32::from_bits((sign << 31) | (f32_exp << 23) | (frac << 20))
}

pub struct Fp8PagedKvCache {
    k_pages: Vec<Vec<u8>>,
    v_pages: Vec<Vec<u8>>,
    block_tables: Vec<BlockTable>,
    allocator: PageAllocator,
    pub seq_len: usize,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    page_stride: usize,
}

impl Fp8PagedKvCache {
    pub fn new(config: &crate::config::ModelConfig, total_pages: usize, block_size: usize) -> Self {
        let page_stride = block_size * config.num_kv_heads * config.head_dim;
        let k_pages = (0..config.num_layers)
            .map(|_| vec![0u8; total_pages * page_stride])
            .collect();
        let v_pages = (0..config.num_layers)
            .map(|_| vec![0u8; total_pages * page_stride])
            .collect();
        let max_blocks = config.max_seq_len.div_ceil(block_size);
        let block_tables = (0..config.num_layers)
            .map(|_| BlockTable::new(max_blocks))
            .collect();

        Self {
            k_pages,
            v_pages,
            block_tables,
            allocator: PageAllocator::new(total_pages),
            seq_len: 0,
            num_layers: config.num_layers,
            num_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            block_size,
            page_stride,
        }
    }

    fn ensure_blocks_for(&mut self, layer: usize, needed_tokens: usize) {
        let needed_blocks = needed_tokens.div_ceil(self.block_size);
        let bt = &mut self.block_tables[layer];
        let current_blocks = bt.num_blocks();
        for _ in current_blocks..needed_blocks {
            let page_id = self
                .allocator
                .allocate()
                .expect("out of FP8 KV cache pages");
            let idx = bt.num_blocks();
            bt.set_block(idx, page_id);
        }
    }

    pub fn append_kv(&mut self, layer: usize, new_k: &[f32], new_v: &[f32], num_new_tokens: usize) {
        let stride = self.num_kv_heads * self.head_dim;
        let total_after = self.seq_len + num_new_tokens;
        self.ensure_blocks_for(layer, total_after);

        for t in 0..num_new_tokens {
            let global_pos = self.seq_len + t;
            let block_idx = global_pos / self.block_size;
            let block_offset = global_pos % self.block_size;
            let phys_page = self.block_tables[layer].get_block(block_idx).unwrap();
            let page_base = phys_page * self.page_stride + block_offset * stride;
            let src_base = t * stride;

            let k_slice = &new_k[src_base..src_base + stride];
            let v_slice = &new_v[src_base..src_base + stride];

            for i in 0..stride {
                self.k_pages[layer][page_base + i] = f32_to_fp8_e4m3(k_slice[i]);
                self.v_pages[layer][page_base + i] = f32_to_fp8_e4m3(v_slice[i]);
            }
        }
    }

    pub fn advance(&mut self, num_tokens: usize) {
        self.seq_len += num_tokens;
    }

    pub fn reset(&mut self) {
        for layer in 0..self.num_layers {
            let pages = self.block_tables[layer].clear();
            for p in pages {
                self.allocator.free(p);
            }
        }
        self.seq_len = 0;
    }

    pub fn k_contiguous(&self, layer: usize, kv_len: usize) -> Vec<f32> {
        let stride = self.num_kv_heads * self.head_dim;
        let mut out = vec![0.0f32; kv_len * stride];
        for pos in 0..kv_len {
            let block_idx = pos / self.block_size;
            let block_offset = pos % self.block_size;
            let phys_page = self.block_tables[layer].get_block(block_idx).unwrap();
            let page_base = phys_page * self.page_stride + block_offset * stride;
            let dst = pos * stride;
            for i in 0..stride {
                out[dst + i] = fp8_e4m3_to_f32(self.k_pages[layer][page_base + i]);
            }
        }
        out
    }

    pub fn v_contiguous(&self, layer: usize, kv_len: usize) -> Vec<f32> {
        let stride = self.num_kv_heads * self.head_dim;
        let mut out = vec![0.0f32; kv_len * stride];
        for pos in 0..kv_len {
            let block_idx = pos / self.block_size;
            let block_offset = pos % self.block_size;
            let phys_page = self.block_tables[layer].get_block(block_idx).unwrap();
            let page_base = phys_page * self.page_stride + block_offset * stride;
            let dst = pos * stride;
            for i in 0..stride {
                out[dst + i] = fp8_e4m3_to_f32(self.v_pages[layer][page_base + i]);
            }
        }
        out
    }

    pub fn memory_bytes_per_token(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn f32_memory_bytes_per_token(&self) -> usize {
        self.num_kv_heads * self.head_dim * 4
    }
}

#[cfg(kani)]
mod kani_proofs {
    // Prove KvCache indexing arithmetic is safe without constructing
    // Vec<Vec<f32>> (which causes CBMC unwinding explosion). We verify
    // that computed offsets stay within the allocated buffer size.

    #[kani::proof]
    fn reseed_prefix_elems_in_bounds() {
        // Pure-integer model of KvCache::reseed_prefix: the shape guard
        // (snapshot covers tokens*stride per layer) plus the capacity
        // invariant (advance keeps seq_len <= max_seq_len) make every
        // subsequent slice in-bounds.
        let num_kv_heads: usize = kani::any();
        let head_dim: usize = kani::any();
        let max_seq_len: usize = kani::any();
        let seq_len: usize = kani::any();
        let tokens: usize = kani::any();
        let snapshot_len: usize = kani::any();

        kani::assume(num_kv_heads >= 1 && num_kv_heads <= 4);
        kani::assume(head_dim >= 1 && head_dim <= 8);
        kani::assume(max_seq_len >= 1 && max_seq_len <= 8);
        kani::assume(tokens >= 1);
        // The reseed only runs when the run has room to advance
        // (bounded before the sum: symbolic usize addition overflows).
        kani::assume(tokens <= max_seq_len);
        kani::assume(seq_len <= max_seq_len - tokens);
        // The shape guard: every layer's snapshot covers the span.
        kani::assume(snapshot_len >= tokens * num_kv_heads * head_dim);

        let stride = num_kv_heads * head_dim;
        let elems = tokens * stride;
        // Guard implies the [..elems] slice is in-bounds...
        assert!(elems <= snapshot_len);
        // ...and append_kv's destination [seq_len*stride .. +elems]
        // stays within the cache's layer size.
        let layer_size = max_seq_len * stride;
        assert!(seq_len * stride + elems <= layer_size);
    }

    #[kani::proof]
    fn append_kv_offsets_in_bounds() {
        let num_kv_heads: usize = kani::any();
        let head_dim: usize = kani::any();
        let max_seq_len: usize = kani::any();
        let seq_len: usize = kani::any();
        let num_new_tokens: usize = kani::any();

        kani::assume(num_kv_heads >= 1 && num_kv_heads <= 4);
        kani::assume(head_dim >= 1 && head_dim <= 8);
        kani::assume(max_seq_len >= 1 && max_seq_len <= 8);
        kani::assume(seq_len <= max_seq_len);
        kani::assume(num_new_tokens >= 1);
        kani::assume(num_new_tokens <= max_seq_len - seq_len);

        let stride = num_kv_heads * head_dim;
        let layer_size = max_seq_len * stride;
        let dst_offset = seq_len * stride;
        let src_len = num_new_tokens * stride;

        // copy_from_slice destination: [dst_offset..dst_offset + src_len]
        assert!(dst_offset + src_len <= layer_size);
        // source slice: [..src_len]
        assert!(src_len <= num_new_tokens * stride);
    }

    #[kani::proof]
    fn k_v_slice_in_bounds() {
        let num_kv_heads: usize = kani::any();
        let head_dim: usize = kani::any();
        let max_seq_len: usize = kani::any();
        let seq_len: usize = kani::any();

        kani::assume(num_kv_heads >= 1 && num_kv_heads <= 4);
        kani::assume(head_dim >= 1 && head_dim <= 8);
        kani::assume(max_seq_len >= 1 && max_seq_len <= 8);
        kani::assume(seq_len <= max_seq_len);

        let layer_size = max_seq_len * num_kv_heads * head_dim;
        let slice_len = seq_len * num_kv_heads * head_dim;

        // k_slice / v_slice: &self.k[layer][..slice_len]
        assert!(slice_len <= layer_size);
    }

    #[kani::proof]
    fn paged_block_table_offset_in_bounds() {
        let block_size: usize = kani::any();
        let num_kv_heads: usize = kani::any();
        let head_dim: usize = kani::any();
        let total_pages: usize = kani::any();
        let pos: usize = kani::any();
        let phys_page: usize = kani::any();

        kani::assume(block_size >= 1 && block_size <= 16);
        kani::assume(num_kv_heads >= 1 && num_kv_heads <= 4);
        kani::assume(head_dim >= 1 && head_dim <= 8);
        kani::assume(total_pages >= 1 && total_pages <= 8);
        kani::assume(phys_page < total_pages);
        kani::assume(pos < total_pages * block_size);

        let stride = num_kv_heads * head_dim;
        let page_stride = block_size * stride;
        let pool_size = total_pages * page_stride;

        let block_offset = pos % block_size;
        let page_base = phys_page * page_stride + block_offset * stride;

        assert!(page_base + stride <= pool_size);
    }

    #[kani::proof]
    fn paged_block_index_in_bounds() {
        let block_size: usize = kani::any();
        let max_seq_len: usize = kani::any();
        let pos: usize = kani::any();

        kani::assume(block_size >= 1 && block_size <= 16);
        kani::assume(max_seq_len >= 1 && max_seq_len <= 64);
        kani::assume(pos < max_seq_len);

        let max_blocks = (max_seq_len + block_size - 1) / block_size;
        let block_idx = pos / block_size;

        assert!(block_idx < max_blocks);
    }

    #[kani::proof]
    fn remaining_capacity_consistent() {
        let max_seq_len: usize = kani::any();
        let seq_len: usize = kani::any();

        kani::assume(max_seq_len >= 1 && max_seq_len <= 64);
        kani::assume(seq_len <= max_seq_len);

        let remaining = max_seq_len - seq_len;
        assert_eq!(seq_len + remaining, max_seq_len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_transfer_f16_cache_roundtrip_is_lossless() {
        // f16 KV storage requires F16C today (KvCache::new keeps use_f16
        // off without it), so the roundtrip is only testable on x86 hosts
        // that have the feature.
        #[cfg(target_arch = "x86_64")]
        if !is_x86_feature_detected!("f16c") {
            return;
        }
        #[cfg(not(target_arch = "x86_64"))]
        return;
        let mut config = ModelConfig::tiny_test();
        config.use_f16_kv = true;
        let mut cache = KvCache::new(&config);
        assert!(cache.use_f16);
        let stride = config.num_kv_heads * config.head_dim;

        for i in 0..4 {
            let k: Vec<f32> = (0..stride).map(|d| (i * 10 + d) as f32 * 0.25).collect();
            let v: Vec<f32> = (0..stride).map(|d| -((i * 10 + d) as f32) * 0.25).collect();
            cache.append_kv(0, &k, &v, 1);
            cache.advance(1);
        }

        let transfer = cache.to_transfer();
        assert_eq!(transfer.seq_len, 4);
        // the f16-stored values must up-convert to exactly what f16 holds
        let expected: Vec<f32> = {
            let raw: Vec<f32> = (0..4)
                .flat_map(|i| (0..stride).map(move |d| (i * 10 + d) as f32 * 0.25))
                .collect();
            let mut enc = vec![0u16; raw.len()];
            append_f32_as_f16(&mut enc, &raw);
            let mut back = vec![0.0f32; raw.len()];
            #[cfg(target_arch = "x86_64")]
            unsafe {
                f16_slice_to_f32(&enc, &mut back);
            }
            back
        };
        assert_eq!(transfer.k_data[0], expected);

        let hydrated = KvCache::from_transfer(transfer, &config);
        assert!(hydrated.use_f16);
        assert_eq!(hydrated.seq_len, 4);
        assert_eq!(hydrated.k_data(0, 4).to_vec(), cache.k_data(0, 4).to_vec());
        assert_eq!(hydrated.v_data(0, 4).to_vec(), cache.v_data(0, 4).to_vec());
    }

    #[test]
    fn test_kv_cache_shift_preserves_data() {
        let config = ModelConfig::tiny_test();
        let mut cache = KvCache::new(&config);
        let stride = config.num_kv_heads * config.head_dim;

        for i in 0..4 {
            let k: Vec<f32> = (0..stride).map(|d| (i * 10 + d) as f32).collect();
            let v: Vec<f32> = (0..stride).map(|d| (i * 10 + d) as f32 * 2.0).collect();
            cache.append_kv(0, &k, &v, 1);
            cache.advance(1);
        }
        assert_eq!(cache.seq_len, 4);

        // shift: keep_from=2 means discard tokens 0,1 and keep tokens 2,3
        cache.shift(2);

        assert_eq!(cache.seq_len, 2);
        assert_eq!(cache.position_offset, 2);

        // After shift, slot 0 should contain what was slot 2 (k = 20+d)
        let k_slice = cache.k_slice(0);
        assert_eq!(k_slice[0], 20.0);
        // slot 1 should contain what was slot 3 (k = 30+d)
        assert_eq!(k_slice[stride], 30.0);
    }

    #[test]
    fn test_kv_cache_position_offset_increments() {
        let config = ModelConfig::tiny_test();
        let mut cache = KvCache::new(&config);
        let stride = config.num_kv_heads * config.head_dim;
        let k = vec![1.0f32; stride];
        let v = vec![2.0f32; stride];

        for _ in 0..4 {
            cache.append_kv(0, &k, &v, 1);
            cache.advance(1);
        }

        cache.shift(2); // discard 2
        assert_eq!(cache.position_offset, 2);

        for _ in 0..2 {
            cache.append_kv(0, &k, &v, 1);
            cache.advance(1);
        }
        cache.shift(2); // discard 2 more
        assert_eq!(cache.position_offset, 4);
    }

    #[test]
    fn test_kv_cache_is_full() {
        let config = ModelConfig::tiny_test();
        let mut cache = KvCache::new(&config);
        assert!(!cache.is_full());

        let stride = config.num_kv_heads * config.head_dim;
        let k = vec![0.0f32; stride * config.max_seq_len];
        let v = vec![0.0f32; stride * config.max_seq_len];
        cache.append_kv(0, &k, &v, config.max_seq_len);
        cache.advance(config.max_seq_len);
        assert!(cache.is_full());

        cache.shift(config.max_seq_len / 2);
        assert!(!cache.is_full());
    }

    #[test]
    fn test_kv_cache_append_and_read() {
        let config = ModelConfig::tiny_test();
        let mut cache = KvCache::new(&config);

        let stride = config.num_kv_heads * config.head_dim;
        let k_data: Vec<f32> = (0..stride).map(|i| i as f32).collect();
        let v_data: Vec<f32> = (0..stride).map(|i| (i as f32) * 2.0).collect();

        cache.append_kv(0, &k_data, &v_data, 1);
        cache.advance(1);

        assert_eq!(cache.seq_len, 1);
        assert_eq!(cache.k_slice(0).len(), stride);
        assert_eq!(cache.k_slice(0)[0], 0.0);
        assert_eq!(cache.v_slice(0)[0], 0.0);
    }

    #[test]
    fn test_compressed_kv_cache_round_trip() {
        use tempura_kernels::turboquant::CpuPolarQuant;

        let config = ModelConfig::tiny_test();
        let compressor = Box::new(CpuPolarQuant::default_3bit());
        let mut cache = KvCache::new_compressed(&config, compressor);

        assert!(cache.is_compressed());

        let stride = config.num_kv_heads * config.head_dim;
        let k_data: Vec<f32> = (0..stride).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let v_data: Vec<f32> = (0..stride).map(|i| (i as f32 + 1.0) * 0.2).collect();

        cache.append_kv(0, &k_data, &v_data, 1);
        cache.advance(1);

        assert_eq!(cache.seq_len, 1);

        let k_out = cache.k_data(0, 1);
        let v_out = cache.v_data(0, 1);
        assert_eq!(k_out.len(), stride);
        assert_eq!(v_out.len(), stride);

        let k_norm: f32 = k_data.iter().map(|x| x * x).sum::<f32>().sqrt();
        let k_diff: f32 = k_data
            .iter()
            .zip(k_out.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(
            k_diff / k_norm < 0.05,
            "k round-trip error {:.4} >= 5%",
            k_diff / k_norm
        );
    }

    #[test]
    fn test_compressed_kv_cache_multiple_appends() {
        use tempura_kernels::turboquant::CpuPolarQuant;

        let config = ModelConfig::tiny_test();
        let compressor = Box::new(CpuPolarQuant::default_3bit());
        let mut cache = KvCache::new_compressed(&config, compressor);

        let stride = config.num_kv_heads * config.head_dim;

        for token in 0..3 {
            let k_data: Vec<f32> = (0..stride)
                .map(|i| (i as f32 + token as f32 + 1.0) * 0.1)
                .collect();
            let v_data: Vec<f32> = (0..stride)
                .map(|i| (i as f32 + token as f32 + 1.0) * 0.2)
                .collect();

            cache.append_kv(0, &k_data, &v_data, 1);
            cache.advance(1);
        }

        assert_eq!(cache.seq_len, 3);
        let k_out = cache.k_data(0, 3);
        assert_eq!(k_out.len(), 3 * stride);
    }

    #[test]
    fn test_compressed_kv_cache_reset() {
        use tempura_kernels::turboquant::CpuPolarQuant;

        let config = ModelConfig::tiny_test();
        let compressor = Box::new(CpuPolarQuant::default_3bit());
        let mut cache = KvCache::new_compressed(&config, compressor);

        let stride = config.num_kv_heads * config.head_dim;
        let k_data: Vec<f32> = (0..stride).map(|i| i as f32 + 1.0).collect();
        let v_data: Vec<f32> = (0..stride).map(|i| i as f32 + 2.0).collect();

        cache.append_kv(0, &k_data, &v_data, 1);
        cache.advance(1);
        cache.reset();

        assert_eq!(cache.seq_len, 0);
        assert!(cache.k_compressed[0].is_none());
    }

    #[test]
    fn test_pool_acquire_release() {
        let config = ModelConfig::tiny_test();
        let mut pool = KvCachePool::new(&config, 3);

        assert_eq!(pool.num_slots(), 3);
        assert_eq!(pool.available(), 3);
        assert_eq!(pool.in_use(), 0);

        let cache1 = pool.acquire().unwrap();
        assert_eq!(pool.available(), 2);
        assert_eq!(pool.in_use(), 1);

        let cache2 = pool.acquire().unwrap();
        let cache3 = pool.acquire().unwrap();
        assert_eq!(pool.available(), 0);
        assert_eq!(pool.in_use(), 3);

        assert!(pool.acquire().is_err());

        pool.release(cache1);
        assert_eq!(pool.available(), 1);

        let _cache4 = pool.acquire().unwrap();
        assert_eq!(pool.available(), 0);

        pool.release(cache2);
        pool.release(cache3);
    }

    #[test]
    fn test_pool_size_one_backward_compat() {
        let config = ModelConfig::tiny_test();
        let mut pool = KvCachePool::new(&config, 1);
        let mut cache = pool.acquire().unwrap();

        let stride = config.num_kv_heads * config.head_dim;
        let k_data: Vec<f32> = (0..stride).map(|i| i as f32).collect();
        let v_data: Vec<f32> = (0..stride).map(|i| (i as f32) * 2.0).collect();

        cache.append_kv(0, &k_data, &v_data, 1);
        cache.advance(1);
        assert_eq!(cache.seq_len, 1);
        assert_eq!(cache.k_slice(0).len(), stride);

        pool.release(cache);
        let cache2 = pool.acquire().unwrap();
        assert_eq!(cache2.seq_len, 0);
    }

    #[test]
    fn test_pool_slot_isolation() {
        let config = ModelConfig::tiny_test();
        let mut pool = KvCachePool::new(&config, 2);

        let mut cache_a = pool.acquire().unwrap();
        let mut cache_b = pool.acquire().unwrap();

        let stride = config.num_kv_heads * config.head_dim;
        let k_a: Vec<f32> = (0..stride).map(|i| i as f32 * 1.0).collect();
        let v_a: Vec<f32> = (0..stride).map(|i| i as f32 * 2.0).collect();
        let k_b: Vec<f32> = (0..stride).map(|i| i as f32 * 10.0).collect();
        let v_b: Vec<f32> = (0..stride).map(|i| i as f32 * 20.0).collect();

        cache_a.append_kv(0, &k_a, &v_a, 1);
        cache_a.advance(1);

        cache_b.append_kv(0, &k_b, &v_b, 1);
        cache_b.advance(1);

        let k_slice_a = cache_a.k_data(0, 1);
        let k_slice_b = cache_b.k_data(0, 1);

        assert_ne!(&*k_slice_a, &*k_slice_b, "slots must be independent");

        for i in 0..stride {
            assert!(
                (k_slice_a[i] - k_a[i]).abs() < 1e-6,
                "slot A k corrupted at {i}"
            );
            assert!(
                (k_slice_b[i] - k_b[i]).abs() < 1e-6,
                "slot B k corrupted at {i}"
            );
        }
    }

    #[test]
    fn test_pool_release_resets_cache() {
        let config = ModelConfig::tiny_test();
        let mut pool = KvCachePool::new(&config, 1);

        let mut cache = pool.acquire().unwrap();
        let stride = config.num_kv_heads * config.head_dim;
        let k_data: Vec<f32> = (0..stride).map(|i| i as f32 + 1.0).collect();
        let v_data = k_data.clone();
        cache.append_kv(0, &k_data, &v_data, 1);
        cache.advance(1);
        assert_eq!(cache.seq_len, 1);

        pool.release(cache);

        let reacquired = pool.acquire().unwrap();
        assert_eq!(reacquired.seq_len, 0, "released cache must be reset");
    }

    #[test]
    fn test_uncompressed_k_data_borrows() {
        let config = ModelConfig::tiny_test();
        let mut cache = KvCache::new(&config);

        let stride = config.num_kv_heads * config.head_dim;
        let k_data: Vec<f32> = (0..stride).map(|i| i as f32).collect();
        let v_data: Vec<f32> = (0..stride).map(|i| i as f32).collect();

        cache.append_kv(0, &k_data, &v_data, 1);

        let result = cache.k_data(0, 1);
        assert!(matches!(result, Cow::Borrowed(_)));
        assert_eq!(result.len(), stride);
    }

    #[test]
    fn test_prefix_cache_store_and_probe() {
        let config = ModelConfig::tiny_test();
        let mut cache = KvCache::new(&config);
        let stride = config.num_kv_heads * config.head_dim;

        let k_data: Vec<f32> = (0..stride * 3).map(|i| i as f32 * 0.1).collect();
        let v_data: Vec<f32> = (0..stride * 3).map(|i| i as f32 * 0.2).collect();
        cache.append_kv(0, &k_data, &v_data, 3);
        cache.advance(3);

        let mut table = PrefixCacheTable::new(10);
        table.store(&[1, 2, 3], &cache);
        assert_eq!(table.len(), 1);

        let matched = table.probe(&[1, 2, 3]).unwrap();
        assert_eq!(matched.matched_len, 3);
        assert_eq!(table.hit_count(), 1);
        assert_eq!(table.tokens_saved(), 3);
    }

    #[test]
    fn test_prefix_cache_identical_prefix_reuse() {
        let config = ModelConfig::tiny_test();
        let mut cache = KvCache::new(&config);
        let stride = config.num_kv_heads * config.head_dim;

        let k_data: Vec<f32> = (0..stride * 2).map(|i| i as f32 * 0.1).collect();
        let v_data: Vec<f32> = (0..stride * 2).map(|i| i as f32 * 0.2).collect();
        cache.append_kv(0, &k_data, &v_data, 2);
        cache.advance(2);

        let mut table = PrefixCacheTable::new(10);
        table.store(&[10, 20], &cache);

        // Two requests with the same prefix get identical KV data
        let match1 = table.probe(&[10, 20]).unwrap();
        let match2 = table.probe(&[10, 20]).unwrap();
        assert_eq!(match1.k_data, match2.k_data);
        assert_eq!(match1.v_data, match2.v_data);
    }

    #[test]
    fn test_prefix_cache_novel_prefix_miss() {
        let config = ModelConfig::tiny_test();
        let mut cache = KvCache::new(&config);
        let stride = config.num_kv_heads * config.head_dim;

        let k_data: Vec<f32> = (0..stride).map(|i| i as f32).collect();
        let v_data = k_data.clone();
        cache.append_kv(0, &k_data, &v_data, 1);
        cache.advance(1);

        let mut table = PrefixCacheTable::new(10);
        table.store(&[1], &cache);

        assert!(table.probe(&[99]).is_none());
    }

    #[test]
    fn test_prefix_cache_lru_eviction() {
        let config = ModelConfig::tiny_test();
        let mut table = PrefixCacheTable::new(2);

        for i in 0..3 {
            let mut cache = KvCache::new(&config);
            let stride = config.num_kv_heads * config.head_dim;
            let k_data: Vec<f32> = (0..stride).map(|j| (i * 100 + j) as f32).collect();
            let v_data = k_data.clone();
            cache.append_kv(0, &k_data, &v_data, 1);
            cache.advance(1);
            table.store(&[i as u32], &cache);
        }

        // Max 2 entries, so the least recently used should be evicted
        assert_eq!(table.len(), 2);
        // Entry [0] was stored first and never accessed, so it should be evicted
        assert!(table.probe(&[0]).is_none());
    }

    #[test]
    fn test_prefix_match_populates_cache() {
        let config = ModelConfig::tiny_test();
        let stride = config.num_kv_heads * config.head_dim;

        let mut source = KvCache::new(&config);
        let k: Vec<f32> = (0..stride * 2).map(|i| (i as f32 + 1.0) * 0.5).collect();
        let v: Vec<f32> = (0..stride * 2).map(|i| (i as f32 + 1.0) * 0.3).collect();
        source.append_kv(0, &k, &v, 2);
        source.advance(2);

        let mut table = PrefixCacheTable::new(10);
        table.store(&[5, 6], &source);

        let prefix_match = table.probe(&[5, 6]).unwrap();

        let mut target = KvCache::new(&config);
        prefix_match.populate_cache(&mut target);

        assert_eq!(target.seq_len, 2);
        assert_eq!(target.k_slice(0), source.k_slice(0));
        assert_eq!(target.v_slice(0), source.v_slice(0));
    }

    #[test]
    fn test_paged_kv_cache_basic() {
        let config = ModelConfig::tiny_test();
        let block_size = 4;
        let total_pages = 16;
        let mut cache = PagedKvCache::new(&config, total_pages, block_size);

        let stride = config.num_kv_heads * config.head_dim;
        let k_data: Vec<f32> = (0..stride).map(|i| i as f32 * 0.1).collect();
        let v_data: Vec<f32> = (0..stride).map(|i| i as f32 * 0.2).collect();

        cache.append_kv(0, &k_data, &v_data, 1);
        cache.advance(1);

        assert_eq!(cache.seq_len, 1);

        let k_out = cache.k_contiguous(0, 1);
        let v_out = cache.v_contiguous(0, 1);
        assert_eq!(k_out.len(), stride);
        assert_eq!(v_out.len(), stride);
        for i in 0..stride {
            assert!(
                (k_out[i] - k_data[i]).abs() < 1e-6,
                "k mismatch at {i}: {} vs {}",
                k_out[i],
                k_data[i]
            );
            assert!((v_out[i] - v_data[i]).abs() < 1e-6, "v mismatch at {i}");
        }
    }

    #[test]
    fn test_paged_kv_cache_multi_token() {
        let config = ModelConfig::tiny_test();
        let block_size = 4;
        let total_pages = 16;
        let mut cache = PagedKvCache::new(&config, total_pages, block_size);

        let stride = config.num_kv_heads * config.head_dim;
        let num_tokens = 7;
        let k_data: Vec<f32> = (0..num_tokens * stride).map(|i| i as f32 * 0.01).collect();
        let v_data: Vec<f32> = (0..num_tokens * stride).map(|i| i as f32 * 0.02).collect();

        cache.append_kv(0, &k_data, &v_data, num_tokens);
        cache.advance(num_tokens);

        assert_eq!(cache.seq_len, 7);

        let k_out = cache.k_contiguous(0, 7);
        for i in 0..num_tokens * stride {
            assert!((k_out[i] - k_data[i]).abs() < 1e-6, "k mismatch at {i}");
        }
    }

    #[test]
    fn test_paged_kv_cache_incremental_append() {
        let config = ModelConfig::tiny_test();
        let block_size = 4;
        let total_pages = 16;
        let mut cache = PagedKvCache::new(&config, total_pages, block_size);

        let stride = config.num_kv_heads * config.head_dim;
        let mut all_k = Vec::new();

        for t in 0..6 {
            let k: Vec<f32> = (0..stride).map(|i| (t * 100 + i) as f32).collect();
            let v: Vec<f32> = (0..stride).map(|i| (t * 200 + i) as f32).collect();
            cache.append_kv(0, &k, &v, 1);
            cache.advance(1);
            all_k.extend_from_slice(&k);
        }

        assert_eq!(cache.seq_len, 6);
        let k_out = cache.k_contiguous(0, 6);
        for i in 0..all_k.len() {
            assert!(
                (k_out[i] - all_k[i]).abs() < 1e-6,
                "k mismatch at {i}: {} vs {}",
                k_out[i],
                all_k[i]
            );
        }
    }

    #[test]
    fn test_paged_kv_cache_reset() {
        let config = ModelConfig::tiny_test();
        let block_size = 4;
        let total_pages = 8;
        let mut cache = PagedKvCache::new(&config, total_pages, block_size);

        let stride = config.num_kv_heads * config.head_dim;
        let k: Vec<f32> = vec![1.0; stride * 5];
        let v = k.clone();
        cache.append_kv(0, &k, &v, 5);
        cache.advance(5);

        let pages_before = cache.remaining_pages();
        cache.reset();
        assert_eq!(cache.seq_len, 0);
        assert_eq!(cache.remaining_pages(), total_pages);
        assert!(cache.remaining_pages() > pages_before);
    }

    #[test]
    fn test_paged_kv_cache_low_waste() {
        let config = ModelConfig::tiny_test();
        let block_size = 16;
        let total_pages = 64;
        let mut cache = PagedKvCache::new(&config, total_pages, block_size);

        let stride = config.num_kv_heads * config.head_dim;
        let k: Vec<f32> = vec![1.0; stride * 100];
        let v = k.clone();
        cache.append_kv(0, &k, &v, 100);
        cache.advance(100);

        let waste = cache.waste_ratio();
        assert!(
            waste < 0.16,
            "waste ratio {waste:.2} should be <16% for block_size=16"
        );
    }

    #[test]
    fn test_paged_matches_contiguous() {
        let config = ModelConfig::tiny_test();

        let mut contiguous = KvCache::new(&config);
        let mut paged = PagedKvCache::new(&config, 32, 4);

        let stride = config.num_kv_heads * config.head_dim;
        for t in 0..10 {
            let k: Vec<f32> = (0..stride).map(|i| (t * 100 + i) as f32 * 0.1).collect();
            let v: Vec<f32> = (0..stride).map(|i| (t * 200 + i) as f32 * 0.1).collect();

            contiguous.append_kv(0, &k, &v, 1);
            contiguous.advance(1);

            paged.append_kv(0, &k, &v, 1);
            paged.advance(1);
        }

        let k_cont = contiguous.k_slice(0);
        let k_paged = paged.k_contiguous(0, 10);
        assert_eq!(k_cont.len(), k_paged.len());
        for i in 0..k_cont.len() {
            assert!(
                (k_cont[i] - k_paged[i]).abs() < 1e-6,
                "k divergence at {i}: contiguous={} paged={}",
                k_cont[i],
                k_paged[i]
            );
        }
    }

    #[test]
    fn test_page_allocator() {
        let mut alloc = PageAllocator::new(4);
        assert_eq!(alloc.available(), 4);
        assert_eq!(alloc.in_use(), 0);

        let p0 = alloc.allocate().unwrap();
        let p1 = alloc.allocate().unwrap();
        assert_eq!(alloc.available(), 2);
        assert_eq!(alloc.in_use(), 2);
        assert_ne!(p0, p1);

        alloc.free(p0);
        assert_eq!(alloc.available(), 3);

        let p2 = alloc.allocate().unwrap();
        assert_eq!(p2, p0);
    }

    #[test]
    fn test_block_table() {
        let mut bt = BlockTable::new(8);
        assert_eq!(bt.num_blocks(), 0);

        bt.set_block(0, 5);
        bt.set_block(1, 3);
        assert_eq!(bt.num_blocks(), 2);
        assert_eq!(bt.get_block(0), Some(5));
        assert_eq!(bt.get_block(1), Some(3));
        assert_eq!(bt.get_block(2), None);

        let freed = bt.clear();
        assert_eq!(freed.len(), 2);
        assert!(freed.contains(&5));
        assert!(freed.contains(&3));
        assert_eq!(bt.num_blocks(), 0);
    }

    #[test]
    fn test_fp8_round_trip() {
        // Values within E4M3 representable range [0.001953125, 448]
        let test_values = [
            0.0f32, 1.0, -1.0, 0.5, -0.5, 0.25, 2.0, 4.0, 8.0, 64.0, 448.0,
        ];
        for &v in &test_values {
            let fp8 = f32_to_fp8_e4m3(v);
            let back = fp8_e4m3_to_f32(fp8);
            if v == 0.0 {
                assert_eq!(back, 0.0, "zero round-trip failed");
            } else {
                let rel_err = ((back - v) / v).abs();
                assert!(
                    rel_err < 0.13,
                    "fp8 round-trip error for {v}: got {back}, rel_err={rel_err}"
                );
            }
        }

        // Values below subnormal min underflow to zero
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(0.001)), 0.0);
        // Values above max clamp to 448
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(1000.0)), 448.0);
    }

    #[test]
    fn test_fp8_paged_kv_cache_basic() {
        let config = ModelConfig::tiny_test();
        let mut cache = Fp8PagedKvCache::new(&config, 32, 4);

        let stride = config.num_kv_heads * config.head_dim;
        let k_data: Vec<f32> = (0..stride).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let v_data: Vec<f32> = (0..stride).map(|i| (i as f32 + 1.0) * 0.2).collect();

        cache.append_kv(0, &k_data, &v_data, 1);
        cache.advance(1);
        assert_eq!(cache.seq_len, 1);

        let k_out = cache.k_contiguous(0, 1);
        assert_eq!(k_out.len(), stride);
        for i in 0..stride {
            let rel_err = if k_data[i].abs() > 0.001 {
                ((k_out[i] - k_data[i]) / k_data[i]).abs()
            } else {
                (k_out[i] - k_data[i]).abs()
            };
            assert!(
                rel_err < 0.15,
                "fp8 k divergence at {i}: got {} expected {} rel_err={}",
                k_out[i],
                k_data[i],
                rel_err
            );
        }
    }

    #[test]
    fn test_fp8_halves_memory() {
        let config = ModelConfig::tiny_test();
        let fp8 = Fp8PagedKvCache::new(&config, 32, 4);
        assert_eq!(
            fp8.memory_bytes_per_token() * 2,
            fp8.f32_memory_bytes_per_token() / 2,
        );
    }

    #[test]
    fn test_fp8_paged_kv_cache_multi_token() {
        let config = ModelConfig::tiny_test();
        let mut cache = Fp8PagedKvCache::new(&config, 32, 4);

        let stride = config.num_kv_heads * config.head_dim;
        for t in 0..6 {
            let k: Vec<f32> = (0..stride).map(|i| (t * 10 + i) as f32 * 0.05).collect();
            let v = k.clone();
            cache.append_kv(0, &k, &v, 1);
            cache.advance(1);
        }

        assert_eq!(cache.seq_len, 6);
        let k_out = cache.k_contiguous(0, 6);
        assert_eq!(k_out.len(), 6 * stride);
    }

    #[test]
    fn test_fp8_paged_kv_cache_reset() {
        let config = ModelConfig::tiny_test();
        let mut cache = Fp8PagedKvCache::new(&config, 16, 4);

        let stride = config.num_kv_heads * config.head_dim;
        let k: Vec<f32> = vec![1.0; stride * 5];
        let v = k.clone();
        cache.append_kv(0, &k, &v, 5);
        cache.advance(5);
        cache.reset();
        assert_eq!(cache.seq_len, 0);
    }

    #[test]
    fn test_prefix_cache_salt_isolation() {
        let config = ModelConfig::tiny_test();
        let stride = config.num_kv_heads * config.head_dim;

        let mut cache = KvCache::new(&config);
        let k: Vec<f32> = (0..stride * 3).map(|i| i as f32).collect();
        let v = k.clone();
        cache.append_kv(0, &k, &v, 3);
        cache.advance(3);

        let mut table = PrefixCacheTable::new(10);

        table.store_with_salt(&[1, 2, 3], &cache, Some("tenant-a"));
        table.store_with_salt(&[1, 2, 3], &cache, Some("tenant-b"));

        assert_eq!(table.len(), 2);

        assert!(table
            .probe_with_salt(&[1, 2, 3], Some("tenant-a"))
            .is_some());
        assert!(table
            .probe_with_salt(&[1, 2, 3], Some("tenant-b"))
            .is_some());
        assert!(table
            .probe_with_salt(&[1, 2, 3], Some("tenant-c"))
            .is_none());
        assert!(table.probe_with_salt(&[1, 2, 3], None).is_none());
    }

    #[test]
    fn test_prefix_cache_would_accept_skips_churn() {
        let config = ModelConfig::tiny_test();
        let stride = config.num_kv_heads * config.head_dim;

        let mk_cache = |fill: f32| {
            let mut c = KvCache::new(&config);
            let k = vec![fill; stride * 4];
            c.append_kv(0, &k, &k, 4);
            c.advance(4);
            c
        };

        // A table at budget: a NEW entry only fits by evicting the LRU.
        let mut table = PrefixCacheTable::with_budget(16, 10);
        let c0 = mk_cache(0.5);
        table.store(&[1, 2, 3, 4], &c0);
        let c1 = mk_cache(0.6);
        table.store(&[5, 6, 7, 8], &c1);
        // Replacing an identical entry is churn -> NOT accepted.
        assert!(!table.would_accept(4, &[5, 6, 7, 8], None));
        // A same-hash different-size mismatch is refused by
        // token_ids.len() != seq_len.
        assert!(!table.would_accept(3, &[5, 6, 7, 8], None));
        // A new 4-token entry fits by evicting the oldest.
        assert!(table.would_accept(4, &[9, 10, 11, 12], None));
        // An over-budget entry: never accepted.
        assert!(!table.would_accept(11, &[9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], None));
        // Everything pinned -> eviction impossible -> refused.
        let mut pinned = PrefixCacheTable::with_budget(16, 6);
        let c = mk_cache(0.7);
        pinned.store(&[1, 2, 3, 4], &c);
        pinned.probe_with_salt(&[1, 2, 3, 4], None); // pins
        assert!(!pinned.would_accept(4, &[9, 10, 11, 12], None));
    }

    #[test]
    fn test_prefix_cache_token_budget_eviction() {
        // The DRAM budget: entries are evicted LRU until a new store
        // fits; an entry larger than the whole budget is refused.
        let config = ModelConfig::tiny_test();
        let stride = config.num_kv_heads * config.head_dim;
        let mut cache = KvCache::new(&config);
        let k: Vec<f32> = vec![0.5; stride * 4];
        let v = k.clone();
        cache.append_kv(0, &k, &v, 4);
        cache.advance(4);

        let mut table = PrefixCacheTable::with_budget(16, 10);
        table.store(&[1, 2, 3, 4], &cache);
        table.store(&[5, 6, 7, 8], &cache);
        assert_eq!(table.len(), 2);
        assert_eq!(table.cached_tokens(), 8);

        // A 4-token entry over a 10-token budget with 8 live: evicts the
        // LRU entry to fit.
        table.store(&[9, 10, 11, 12], &cache);
        assert_eq!(table.len(), 2);
        assert_eq!(table.cached_tokens(), 8);
        assert!(table.probe(&[1, 2, 3, 4]).is_none(), "LRU entry evicted");
        assert!(table.probe(&[9, 10, 11, 12]).is_some());
    }

    #[test]
    fn test_prefix_cache_oversized_entry_refused() {
        let config = ModelConfig::tiny_test();
        let stride = config.num_kv_heads * config.head_dim;
        let mut cache = KvCache::new(&config);
        let k: Vec<f32> = vec![0.25; stride * 8];
        let v = k.clone();
        cache.append_kv(0, &k, &v, 8);
        cache.advance(8);

        let mut table = PrefixCacheTable::with_budget(16, 4);
        table.store(&[1, 2, 3, 4, 5, 6, 7, 8], &cache);
        assert_eq!(table.len(), 0, "entry larger than the budget is refused");
        assert_eq!(table.cached_tokens(), 0);
    }

    #[test]
    fn test_prefix_cache_probe_for_reuse_does_not_pin() {
        // Advisory probes must not make entries un-evictable.
        let config = ModelConfig::tiny_test();
        let stride = config.num_kv_heads * config.head_dim;
        let mut cache = KvCache::new(&config);
        let k: Vec<f32> = vec![0.75; stride * 2];
        let v = k.clone();
        cache.append_kv(0, &k, &v, 2);
        cache.advance(2);

        let mut table = PrefixCacheTable::new(1);
        table.store(&[1, 2], &cache);
        assert!(table.probe_for_reuse(&[1, 2], None).is_some());
        assert_eq!(table.tokens_saved(), 2);

        // max_entries=1: the next store must be able to evict the
        // probed entry (a pinned entry would block eviction and the
        // store would be refused).
        table.store(&[3, 4], &cache);
        assert_eq!(table.len(), 1);
        assert!(table.probe(&[3, 4]).is_some());
        assert!(table.probe(&[1, 2]).is_none());
    }

    #[test]
    fn test_kv_cache_reseed_prefix_roundtrip() {
        // The serving-reuse core: a snapshot taken from a cache that
        // prefilled N tokens, written into a FRESH cache, reproduces the
        // original's KV bit-for-bit.
        let config = ModelConfig::tiny_test();
        let stride = config.num_kv_heads * config.head_dim;

        let mut orig = KvCache::new(&config);
        let layers = orig.num_layers;
        let n = 5;
        let k: Vec<f32> = (0..stride * n * layers)
            .map(|i| (i % 97) as f32 * 0.03)
            .collect();
        let v: Vec<f32> = (0..stride * n * layers)
            .map(|i| (i % 89) as f32 * -0.02)
            .collect();
        for l in 0..layers {
            let ks = &k[l * stride * n..(l + 1) * stride * n];
            let vs = &v[l * stride * n..(l + 1) * stride * n];
            orig.append_kv(l, ks, vs, n);
        }
        orig.advance(n);

        let mut table = PrefixCacheTable::new(4);
        let tokens: Vec<u32> = (0..n as u32).map(|i| i + 7).collect();
        table.store(&tokens, &orig);

        let m = table.probe_for_reuse(&tokens, None).unwrap();
        assert_eq!(m.matched_len, n);

        let mut fresh = KvCache::new(&config);
        assert!(fresh.reseed_prefix(&m.k_data, &m.v_data, m.matched_len));
        assert_eq!(fresh.seq_len, n);
        for l in 0..layers {
            assert_eq!(fresh.k_data(l, n).as_ref(), orig.k_data(l, n).as_ref());
            assert_eq!(fresh.v_data(l, n).as_ref(), orig.v_data(l, n).as_ref());
        }

        // Shape mismatch refuses instead of panicking.
        let mut small = KvCache::new(&config);
        assert!(!small.reseed_prefix(&m.k_data[..1], &m.v_data, m.matched_len));
        assert_eq!(small.seq_len, 0);
    }

    #[test]
    fn test_hybrid_kv_cache_sizing() {
        use crate::config::LayerKind;
        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 4;
        cfg.layer_kinds = Some(vec![
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::DeltaNet,
            LayerKind::Attention,
        ]);

        let cache = KvCache::new(&cfg);
        assert_eq!(cache.k.len(), 1);

        let stride = cfg.num_kv_heads * cfg.head_dim;
        let k = vec![1.0f32; stride];
        let v = vec![2.0f32; stride];
        let mut cache = cache;
        cache.append_kv(0, &k, &v, 1);
        cache.advance(1);
        assert_eq!(cache.seq_len, 1);
        let k_out = cache.k_data(0, 1);
        assert_eq!(k_out.len(), stride);
        assert_eq!(k_out[0], 1.0);
    }

    /// Property twins for the f16/e4m3 KV storage classes (#38/E7):
    /// the f16 encode/decode (`f32_slice_to_f16_bits` /
    /// `f16_bits_to_f32_slice` / the `f16_storage_roundtrip` production
    /// entry / the `KvSnapshot` raw-bits arms) and the two e4m3 KV
    /// encoders (the paged FP8 pool's local `f32_to_fp8_e4m3` pair and
    /// the shared `tempura_kernels::e4m3` helper behind
    /// `KvSnapshot::from_f32_as_e4m3`). The fixed-value pins above
    /// (`test_fp8_round_trip`, `to_transfer_f16_cache_roundtrip_is_lossless`)
    /// stay; these carry the random-input bounds.
    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        /// The full 32-bit pattern space: f32 subnormals, the f16/e4m3
        /// dynamic-range ceilings, infinities and NaN payloads all reach
        /// their documented branch.
        fn any_f32_bits() -> impl Strategy<Value = f32> {
            any::<u32>().prop_map(f32::from_bits)
        }

        /// Random buffers (1..40 elements): lengths cross the 8-wide F16C
        /// block boundary so both the SIMD body and the scalar tail run.
        fn any_f32_buf() -> impl Strategy<Value = Vec<f32>> {
            proptest::collection::vec(any_f32_bits(), 1..40)
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(512))]

            /// f16 KV storage round-trip over random finite values:
            /// RNE precision bounds per range class, signed-zero and
            /// exactly-representable handling, sign preservation,
            /// idempotence (the "lossless by construction" identity the
            /// KvSnapshot doc states), and the SIMD path must agree with
            /// the `half` crate's reference RNE bit-for-bit on finite
            /// input. Special values as the code documents: NaN -> NaN,
            /// +-inf -> +-inf, overflow beyond the f16 ceiling -> +-inf.
            #[test]
            fn prop_f16_kv_storage_roundtrip(buf in any_f32_buf()) {
                let mut bits = vec![0u16; buf.len()];
                f32_slice_to_f16_bits(&buf, &mut bits);
                let mut back = vec![0.0f32; buf.len()];
                f16_bits_to_f32_slice(&bits, &mut back);

                for (i, (&x, &rt)) in buf.iter().zip(back.iter()).enumerate() {
                    if x.is_nan() {
                        prop_assert!(rt.is_nan(), "idx {}: NaN did not stay NaN", i);
                        continue;
                    }
                    if x.is_infinite() {
                        prop_assert_eq!(rt.to_bits(), x.to_bits(), "idx {}: inf sign/value changed", i);
                        continue;
                    }
                    let ax = x.abs();
                    if ax > 65504.0 {
                        // Overflow: RNE sends the value to +-inf or back
                        // to the max finite (the rounding boundary); the
                        // half-crate cross-check pins which, exactly.
                        prop_assert!(
                            rt.is_infinite() || rt == 65504.0 * x.signum(),
                            "idx {}: {:e} -> {:e}", i, x, rt
                        );
                    } else if x == 0.0 {
                        prop_assert_eq!(rt.to_bits(), x.to_bits(), "idx {}: signed zero changed", i);
                    } else if ax >= 2.0f32.powi(-14) {
                        // f16 normal range: half-ulp of a 10-mantissa
                        // format = 2^-11 worst case.
                        let rel = ((rt as f64) - (x as f64)).abs() / (ax as f64);
                        prop_assert!(rel <= 2f64.powi(-11) + 1e-12, "idx {}: rel {:.9} for {:e}", i, rel, x);
                    } else {
                        // f16 subnormal range (grid step 2^-24): absolute
                        // error <= half-step = 2^-25.
                        let abs = ((rt as f64) - (x as f64)).abs();
                        prop_assert!(abs <= 2f64.powi(-25) + 1e-15, "idx {}: abs {:.3e} for {:e}", i, abs, x);
                    }

                    // Exactly f16-representable normals (top-10 mantissa
                    // bits only, exponent inside [2^-14, 2^15)) must
                    // round-trip bitwise -- the identity the raw-bit
                    // snapshot arm relies on.
                    let bits32 = x.to_bits();
                    let exp = ((bits32 >> 23) & 0xFF) as i32;
                    if (113..=142).contains(&exp) && bits32 & 0x1FFF == 0 {
                        prop_assert_eq!(rt.to_bits(), bits32, "idx {}: representable {:e} changed", i, x);
                    }

                    // Sign + idempotence: a value that already holds f16
                    // bits re-encodes to the SAME bits.
                    prop_assert_eq!(rt.is_sign_negative(), x.is_sign_negative(), "idx {}", i);
                    let mut bits2 = [0u16; 1];
                    f32_slice_to_f16_bits(&[rt], &mut bits2);
                    prop_assert_eq!(bits2[0], bits[i], "idx {}: re-encode not idempotent", i);

                    // SIMD path == the scalar `half` reference, bitwise,
                    // for finite input (F16C RNE vs half's RNE).
                    prop_assert_eq!(
                        bits[i],
                        half::f16::from_f32(x).to_bits(),
                        "idx {}: SIMD/scalar encode disagree for {:e}", i, x
                    );
                }

                // The production entry point (model.rs rounds every
                // appended f16-cache row through this) must produce the
                // same storage class as the explicit encode/decode pair
                // -- bitwise, so NaN payloads compare too.
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("f16c") {
                        let mut via_entry = buf.clone();
                        f16_storage_roundtrip(&mut via_entry);
                        let entry_bits: Vec<u32> =
                            via_entry.iter().map(|v| v.to_bits()).collect();
                        let pair_bits: Vec<u32> = back.iter().map(|v| v.to_bits()).collect();
                        prop_assert_eq!(entry_bits, pair_bits);
                    }
                }
            }

            /// The paged FP8 pool's e4m3 encode/decode round-trip
            /// (`Fp8PagedKvCache`): bounds within e4m3's dynamic range as
            /// the production code assumes. The top-range collapse (issue
            /// #41, found by this property on its first seeded run) is
            /// FIXED: the encoder no longer treats biased exp 15 as
            /// reserved -- per OCP E4M3FN exp 15 is a valid finite binade
            /// ([256, 448], only 0x7F is NaN), so [256, 448) encodes
            /// granularly and the [248, 256) round-half-up carry strip
            /// lands on 256.0 (the worst observed rel err 0.806 at x=248
            /// is now 0.032). The granular classes now match the shared
            /// `tempura_kernels::e4m3` helper (prop_shared_
            /// e4m3_kv_roundtrip_bounds below) class-for-class; the
            /// remaining intentional convention differences are the
            /// saturation/NaN arms (pool: NaN/Inf -> sign-kept 448;
            /// shared: NaN -> 480 via 0x7F) and the tie rule
            /// (pool: round-half-up; shared: RNE).
            #[test]
            fn prop_fp8_e4m3_kv_roundtrip_bounds(x in any_f32_bits()) {
                let back = fp8_e4m3_to_f32(f32_to_fp8_e4m3(x));

                if x.is_nan() || x.is_infinite() {
                    // The pool's convention: non-finite -> max finite
                    // (sign kept from the sign bit), never NaN on read.
                    let sat = if x.is_sign_negative() { -448.0 } else { 448.0 };
                    prop_assert_eq!(back, sat);
                    return Ok(());
                }
                let ax = x.abs();
                if ax >= 448.0 {
                    // Saturation at 448, the max finite (the >= 448 early
                    // clamp; [448, 464) would RNE-round to 448 anyway).
                    let sat = if x.is_sign_negative() { -448.0 } else { 448.0 };
                    prop_assert_eq!(back, sat, "clamp class for {:e}", x);
                } else if x == 0.0 {
                    prop_assert_eq!(back.to_bits(), x.to_bits());
                } else if ax >= 2.0f32.powi(-6) {
                    // Granular normal range [2^-6, 448) -- the FULL range
                    // including the top binade [256, 448): round-half-up
                    // drop of 20 mantissa bits -- half-ulp of a
                    // 3-mantissa format.
                    let rel = ((back as f64) - (x as f64)).abs() / (ax as f64);
                    prop_assert!(rel <= 0.0625 + 1e-9, "rel {:.6} for {:e}", rel, x);
                } else {
                    // Below the min normal: flushed to SIGNED zero (both
                    // the < 2^-9 underflow check and the e4m3_exp <= 0
                    // path land here).
                    prop_assert_eq!(back.to_bits(), if x.is_sign_negative() {
                        (-0.0f32).to_bits()
                    } else {
                        0.0f32.to_bits()
                    }, "FTZ class for {:e}", x);
                }

                if x.is_finite() {
                    prop_assert_eq!(back.is_sign_negative(), x.is_sign_negative());
                    // Idempotence: every decoded value sits on the pool's
                    // own grid, so re-encoding is the identity.
                    prop_assert_eq!(
                        fp8_e4m3_to_f32(f32_to_fp8_e4m3(back)).to_bits(),
                        back.to_bits()
                    );
                }
            }

            /// The #41 gap-closed property: the pool encoder never emits
            /// the e4m3 NaN slot (0x7F) for finite input -- the decode
            /// path maps it to NaN, which the pool contract forbids on
            /// read. The fixed exp-15 binade stops one mantissa short of
            /// the slot (x < 448 rounds to <= 0x7E; the [248, 256) carry
            /// lands on 0x78 = 256).
            #[test]
            fn prop_fp8_e4m3_encoder_never_emits_nan_slot(x in any_f32_bits()) {
                if !x.is_finite() {
                    return Ok(());
                }
                prop_assert_ne!(f32_to_fp8_e4m3(x) & 0x7F, 0x7F, "NaN slot for {:e}", x);
            }

            /// The top-binade value range the #38 round named and #41
            /// fixed: values in the previously-collapsed band [248, 448)
            /// round-trip within half-ulp -- never clamped to 448 short of
            /// saturation -- at every sampled point of the band, both
            /// signs, including the [248, 256) carry strip.
            #[test]
            fn prop_fp8_e4m3_top_binade_is_granular(negative in any::<bool>()) {
                // sweep [248, 448) at 2^-4 granularity plus the exact grid
                // points around the strip edges
                let mut xs: Vec<f32> = (0..4096)
                    .map(|i| 248.0f32 + (i as f32) * 0.048828125)
                    .collect();
                xs.extend([248.0, 252.0, 255.9, 256.0, 264.0, 300.0, 341.333313, 447.9]);
                for &x in &xs {
                    let x = if negative { -x } else { x };
                    let back = fp8_e4m3_to_f32(f32_to_fp8_e4m3(x));
                    let rel = ((back as f64) - (x as f64)).abs() / (x as f64).abs();
                    prop_assert!(rel <= 0.0625 + 1e-9, "rel {:.6} for {:e}", rel, x);
                }
                // the worst-case value from the issue: 248 carried to 256
                // (0.032 rel), not clamped to 448 (the 0.806 collapse)
                prop_assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(248.0)), 256.0);
                prop_assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(-248.0)), -256.0);
            }

            /// The shared-helper e4m3 arm the raw-bit snapshot path uses
            /// (`KvSnapshot::from_f32_as_e4m3` -> `read_f32`, backed by
            /// `tempura_kernels::e4m3`): RNE across e4m3's FULL dynamic
            /// range -- the top binade [256, 448] included, unlike the
            /// paged encoder above -- with the documented FTZ
            /// (subnormals -> signed zero) and saturation conventions.
            #[test]
            fn prop_shared_e4m3_kv_roundtrip_bounds(x in any_f32_bits()) {
                let snapshot = KvSnapshot::from_f32_as_e4m3(&[x]);
                let mut scratch = Vec::new();
                let back = snapshot.read_f32(&mut scratch)[0];

                if x.is_nan() {
                    // The writer normalizes NaN to 0x7F (sign dropped);
                    // the decoder maps 0x7F through its documented normal
                    // path to 480.0 (e4m3.rs module docs).
                    prop_assert_eq!(back, 480.0);
                    return Ok(());
                }
                if x.is_infinite() || x.abs() > 448.0 {
                    let sat = if x.is_sign_negative() { -448.0 } else { 448.0 };
                    prop_assert_eq!(back, sat, "saturation for {:e}", x);
                    return Ok(());
                }
                let ax = x.abs();
                if x == 0.0 {
                    prop_assert_eq!(back.to_bits(), x.to_bits());
                } else if ax >= 2.0f32.powi(-6) {
                    // Full normal range [2^-6, 448] including the top
                    // binade: half-ulp of a 3-mantissa format.
                    let rel = ((back as f64) - (x as f64)).abs() / (ax as f64);
                    prop_assert!(rel <= 0.0625 + 1e-9, "rel {:.6} for {:e}", rel, x);
                } else {
                    // Documented subnormal flush (e4m3.rs PRECISION
                    // DECISION): anything below the min normal reads as
                    // signed zero.
                    prop_assert_eq!(back.to_bits(), if x.is_sign_negative() {
                        (-0.0f32).to_bits()
                    } else {
                        0.0f32.to_bits()
                    }, "FTZ class for {:e}", x);
                }
                prop_assert_eq!(back.is_sign_negative(), x.is_sign_negative());
                // Idempotence: decoded values sit on the e4m3 grid.
                let snapshot2 = KvSnapshot::from_f32_as_e4m3(&[back]);
                let mut scratch2 = Vec::new();
                prop_assert_eq!(snapshot2.read_f32(&mut scratch2)[0].to_bits(), back.to_bits());
            }

            /// The f16 raw-bit snapshot arm (`KvSnapshot::from_f32_as_f16`
            /// -> `read_f32`): the snapshot/seed path's own f16 storage
            /// round-trip must agree bitwise with the encode/decode pair
            /// the contiguous cache uses.
            #[test]
            fn prop_f16_kv_snapshot_arm_matches_storage(buf in any_f32_buf()) {
                let snapshot = KvSnapshot::from_f32_as_f16(&buf);
                let mut scratch = Vec::new();
                let via_snapshot: Vec<u32> =
                    snapshot.read_f32(&mut scratch).iter().map(|v| v.to_bits()).collect();

                let mut bits = vec![0u16; buf.len()];
                f32_slice_to_f16_bits(&buf, &mut bits);
                let mut via_storage = vec![0.0f32; buf.len()];
                f16_bits_to_f32_slice(&bits, &mut via_storage);
                let via_storage: Vec<u32> = via_storage.iter().map(|v| v.to_bits()).collect();

                prop_assert_eq!(via_snapshot, via_storage);
            }
        }
    }
}

#[cfg(kani)]
mod cutile_pool_proofs {
    // ------------------------------------------------------------------
    // Mirrors of CutileKvCache pool-path index math (engine/src/
    // cutile_kv_cache.rs is `cutile`-gated, so its harnesses would never
    // run in the default-feature CI kani job; the arithmetic is restated
    // here 1:1 with the source function named in each harness).
    // ------------------------------------------------------------------

    /// Mirrors CutileKvCache::effective_dims (MLA arm): the latent row is
    /// padded up to the next power of two -- the pool width is pow2,
    /// >= cache_dim, and < 2x cache_dim (no over-allocation).
    #[kani::proof]
    #[kani::unwind(7)]
    fn cutile_mla_pool_width_pow2_pad() {
        let kv_lora: usize = kani::any();
        let rope: usize = kani::any();
        kani::assume(kv_lora >= 1 && kv_lora <= 24);
        kani::assume(rope >= 1 && rope <= 16);
        let cache_dim = kv_lora + rope;
        let mut hd = 1usize;
        while hd < cache_dim {
            hd *= 2;
        }
        assert!(hd >= cache_dim);
        assert!(hd < 2 * cache_dim);
        assert!(hd.is_power_of_two());
    }

    /// Mirrors CutileKvCache::pages_for_tokens: page coverage is exact at
    /// page granularity.
    #[kani::proof]
    fn cutile_pages_for_tokens_covers() {
        let tokens: usize = kani::any();
        kani::assume(tokens <= 1024);
        // PAGED_BLOCK_SIZE (cutile-gated const; value pinned here from
        // kernels/src/cutile_flash_attention.rs)
        let block = 16usize;
        let pages = tokens.div_ceil(block);
        assert!(pages * block >= tokens);
        if tokens > 0 {
            assert!(pages >= 1);
            assert!((pages - 1) * block < tokens);
        }
    }

    /// Mirrors CutileKvCache::append_host: dst = seq_len * stride and
    /// src_len = num_new_tokens * stride stay inside the per-layer mirror
    /// whenever seq_len + num_new_tokens <= capacity (tokens).
    #[kani::proof]
    fn cutile_append_host_offset_in_bounds() {
        let seq_len: usize = kani::any();
        let num_new: usize = kani::any();
        let stride: usize = kani::any();
        let capacity: usize = kani::any();
        kani::assume(stride >= 1 && stride <= 64);
        kani::assume(capacity >= 1 && capacity <= 32);
        // modeled as num_new <= capacity - seq_len (a direct
        // seq_len + num_new <= capacity assume overflows on symbolic
        // usize near usize::MAX before the property is even stated)
        kani::assume(seq_len <= capacity);
        kani::assume(num_new >= 1 && num_new <= capacity - seq_len);
        let dst = seq_len * stride;
        let src_len = num_new * stride;
        assert!(dst + src_len <= capacity * stride);
    }

    /// Mirrors CutileKvCache::kv_base_byte_offset: the run's element
    /// offset stays within a pool sized for total_pages.
    #[kani::proof]
    fn cutile_kv_base_offset_in_bounds() {
        let base_page: usize = kani::any();
        let total_pages: usize = kani::any();
        let kv_dim: usize = kani::any();
        kani::assume(kv_dim >= 1 && kv_dim <= 128);
        kani::assume(total_pages >= 1 && total_pages <= 16);
        kani::assume(base_page < total_pages);
        // PAGED_BLOCK_SIZE (cutile-gated const; value pinned here from
        // kernels/src/cutile_flash_attention.rs)
        let block = 16usize;
        assert!(base_page * block * kv_dim < total_pages * block * kv_dim);
    }
}
