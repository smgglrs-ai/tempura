/// GPU-resident KV cache.
///
/// Maintains a host-side mirror of K and V data per layer (for CPU attention
/// and prefill flash attention) and a GPU-side flat cache (for future GPU
/// decode attention).
///
/// GPU layout: `k_device[layer]` is a flat 1-D tensor of
/// `gpu_max_seq_len * kv_dim` f32 elements in interleaved layout
/// `[gpu_max_seq_len, n_kv_heads, head_dim]`.  This matches the host mirror
/// layout exactly, enabling a single D->D `cuMemcpyDtoDAsync` per new token
/// per K or V per layer (2 copies total per layer), vs. the n_kv_heads x 2
/// scatter copies that a per-head-contiguous layout would require.
///
/// The GPU cache is populated by `append_device` and is reserved for a future
/// GPU-side decode attention kernel.  Current decode attention reads from the
/// host mirror via `get_kv_host_slices`.
use std::sync::Arc;

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use tempura_kernels::KernelError;

use crate::config::ModelConfig;

/// Recoverable KV-pool exhaustion: what a failed run growth needed vs
/// what the pool had free.  Carried up to the batch scheduler, which
/// picks a swap victim ([`CutileKvCache::swap_out`]) and retries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolExhausted {
    /// Pages the failing growth NEEDED (raw need, page-granular).
    pub need_pages: usize,
    /// Pages free in the pool at failure time (the COUNT -- may exceed
    /// `need_pages` when the pool is fragmented).
    pub free_pages: usize,
    /// Largest CONTIGUOUS free run at failure time -- what an
    /// allocation could actually use.  `free_pages >= need_pages >
    /// largest_free_run` is the fragmentation signature (the
    /// 2026-12-08d swap-thrash livelock printed "need 320, 368 free"
    /// while no contiguous 320-page run existed).
    pub largest_free_run: usize,
}

/// [`CutileKvCache::try_ensure_capacity`] error: pool exhaustion is
/// RECOVERABLE (evict + retry); kernel errors are not.
#[derive(Debug)]
pub enum EnsureCapacityError {
    Exhausted(PoolExhausted),
    Kernel(KernelError),
}

/// Maximum number of tokens stored in the GPU-resident KV cache.
///
/// Set to 4096.  For models with `max_seq_len > GPU_KV_MAX_SEQ_LEN` the GPU
/// cache covers the first 4096 positions; sequences beyond that skip the GPU
/// cache update (host mirror remains authoritative).
pub const GPU_KV_MAX_SEQ_LEN: usize = 4096;

/// KV pool storage dtype (the p24 f16 pool + the e4m3 follow-on).
/// f16 = the default (128 KiB/token for Llama-8B GQA); e4m3 = opt-in
/// via TEMPURA_KV_DTYPE=e4m3 (64 KiB/token, vLLM's production KV
/// density; 3 mantissa bits -- quality-gated, see docs/status).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F32,
    F16,
    E4M3,
}

impl KvDtype {
    /// Serving-pool dtype from the environment: TEMPURA_KV_DTYPE
    /// (f32|f16|e4m3, default f16), with TEMPURA_KV_F32=1 as an f32
    /// alias (existing status references / bisect workflows use it).
    /// ONE parse point shared by model.rs new_kv_pool and eval.rs.
    pub fn from_env() -> Self {
        if std::env::var("TEMPURA_KV_F32").as_deref() == Ok("1") {
            return KvDtype::F32;
        }
        match std::env::var("TEMPURA_KV_DTYPE").as_deref() {
            Ok("f32") => KvDtype::F32,
            Ok("e4m3") => KvDtype::E4M3,
            // f16 and anything unset/unknown: the default.  An invalid
            // value falls back to the default rather than failing the
            // server -- the banner prints the resolved dtype.
            _ => KvDtype::F16,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            KvDtype::F32 => "f32",
            KvDtype::F16 => "f16",
            KvDtype::E4M3 => "e4m3",
        }
    }
}

/// Per-layer pool/device tensors, dtype-tagged (p24 f16 serving pool;
/// e4m3 follow-on).  Raw-pointer sites are dtype-ERASED (a pointer is a
/// pointer); only the byte-offset math and the typed readers branch on
/// the variant.
pub enum LayerTensors {
    F32(Vec<Arc<Tensor<f32>>>),
    F16(Vec<Arc<Tensor<half::f16>>>),
    E4M3(Vec<Arc<Tensor<u8>>>),
}

impl LayerTensors {
    pub fn kv_dtype(&self) -> KvDtype {
        match self {
            LayerTensors::F32(_) => KvDtype::F32,
            LayerTensors::F16(_) => KvDtype::F16,
            LayerTensors::E4M3(_) => KvDtype::E4M3,
        }
    }
    pub fn is_f16(&self) -> bool {
        matches!(self, LayerTensors::F16(_))
    }
    pub fn elem_size(&self) -> usize {
        match self {
            LayerTensors::F32(_) => std::mem::size_of::<f32>(),
            LayerTensors::F16(_) => std::mem::size_of::<half::f16>(),
            LayerTensors::E4M3(_) => std::mem::size_of::<u8>(),
        }
    }
    pub fn ptr(&self, layer: usize) -> u64 {
        match self {
            LayerTensors::F32(v) => v[layer].device_pointer().cu_deviceptr(),
            LayerTensors::F16(v) => v[layer].device_pointer().cu_deviceptr(),
            LayerTensors::E4M3(v) => v[layer].device_pointer().cu_deviceptr(),
        }
    }
    pub fn f32_tensor(&self, layer: usize) -> Option<Arc<Tensor<f32>>> {
        match self {
            LayerTensors::F32(v) => Some(Arc::clone(&v[layer])),
            LayerTensors::F16(_) | LayerTensors::E4M3(_) => None,
        }
    }
    pub fn f16_tensor(&self, layer: usize) -> Option<Arc<Tensor<half::f16>>> {
        match self {
            LayerTensors::F32(_) | LayerTensors::E4M3(_) => None,
            LayerTensors::F16(v) => Some(Arc::clone(&v[layer])),
        }
    }
    pub fn e4m3_tensor(&self, layer: usize) -> Option<Arc<Tensor<u8>>> {
        match self {
            LayerTensors::F32(_) | LayerTensors::F16(_) => None,
            LayerTensors::E4M3(v) => Some(Arc::clone(&v[layer])),
        }
    }

    /// A new LayerTensors sharing the SAME device tensors (Arc clones).
    /// Used by [`CutileKvCache::spec_row_views`].
    pub fn share(&self) -> LayerTensors {
        match self {
            LayerTensors::F32(v) => LayerTensors::F32(v.clone()),
            LayerTensors::F16(v) => LayerTensors::F16(v.clone()),
            LayerTensors::E4M3(v) => LayerTensors::E4M3(v.clone()),
        }
    }
}

/// Paged-attention pool views, dtype-tagged (see [`LayerTensors`]).
pub enum PagedAttnViews {
    F32(Arc<Tensor<f32>>, Arc<Tensor<f32>>),
    F16(Arc<Tensor<half::f16>>, Arc<Tensor<half::f16>>),
    E4M3(Arc<Tensor<u8>>, Arc<Tensor<u8>>),
}

pub struct CutileKvCache {
    /// Host mirrors: k_host[layer] is flat [max_seq_len * kv_dim].
    k_host: Vec<Vec<f32>>,
    v_host: Vec<Vec<f32>>,
    seq_len: usize,
    n_layers: usize,
    kv_dim: usize,
    max_seq_len: usize,
    stream: Arc<Stream>,

    /// GPU-resident KV cache: k_device[layer] is flat [gpu_max_seq_len * kv_dim].
    /// Layout matches the host mirror: interleaved [token, kv_head, head_dim].
    /// Populated by `append_device`; empty when `gpu_max_seq_len == 0`.
    /// F16 variant = the p24 f16 serving pool (halved KV density).
    k_device: LayerTensors,
    v_device: LayerTensors,
    /// MLA K-only latent pool: V is a VIEW of K (the latent row's first
    /// kv_lora columns are exactly the V content; the attention reads V
    /// only through that prefix).  When set, `d2d_into_pool` skips the
    /// duplicate V write (halving the KV append traffic) and
    /// `paged_attn_inputs` hands out K's tensor as the V view.
    v_views_k: bool,
    gpu_max_seq_len: usize,
    /// True when `append_device_gpu_only` has been called at least once since the
    /// last `sync_host_from_device`.  Signals that the host mirror is stale for
    /// the tokens appended without a D->H update.
    host_stale: bool,
    /// SHARED page pool (p20 step 4b-2): when set, this cache holds a
    /// CONTIGUOUS RUN of `run_pages` pages starting at `base_page`
    /// inside the pool (k_device/v_device point at the POOL tensors),
    /// grown on demand with headroom via extend-in-place-or-realloc.
    /// `None` = dedicated buffers (all pre-pool behavior, base 0).
    ///
    /// SINGLE-CLIENT INVARIANT: the wired configuration (one shared
    /// session cache per pool) keeps `base_page == 0` structurally --
    /// `kv_device_tensors`/`paged_attn_inputs` debug_assert it.  Adding a
    /// second client (concurrent sessions / GPU batch decode) requires
    /// making the raw-pointer call sites base-offset aware (the ~25
    /// uniform `kv_device_tensors(...).device_pointer()` extractions --
    /// see the 4b-2 notes in AGENTS.md).
    pool: Option<Arc<std::sync::Mutex<GpuKvPagePool>>>,
    base_page: usize,
    run_pages: usize,
    /// Bumped on every capacity change (see [`Self::capacity_gen`]).
    capacity_gen: usize,
    /// Identity block table for the paged attention kernel, rank-2
    /// [max_blocks, 1] (rank-1 gather views do not JIT -- see
    /// cutile_flash_attn_heads_paged).  The GPU pool is contiguous, so
    /// logical block i IS physical page i.  Lazily allocated once;
    /// contents never change, so the pointer is CUDA-graph stable.
    block_table_dev: Option<Arc<Tensor<i32>>>,
    /// Bits-checksum of the host mirror's live prefix at swap_out --
    /// swap_in verifies its device readback against it (p24 A/B debug).
    swap_checksum: Option<u64>,
    /// Device scalar holding the current kv_len for the paged attention
    /// kernel (read at EXECUTION time, not launch time -- CUDA-graph
    /// safe, the kv_scatter_write device-offset pattern).  Lazily
    /// allocated once; the VALUE is updated via async H2D before each
    /// paged launch.
    kv_len_dev: Option<Arc<Tensor<i32>>>,
    /// Lazily-allocated f16 staging for the append path: the f32 source is
    /// cast into it (cutile_cast_f32_f16), then D2D-copied into the pool.
    /// Resized to exactly ceil(n/CAST_B)*CAST_B per use (stable within a
    /// phase: decode = kv_dim, prefill = chunk*kv_dim).
    f16_stage: Option<Arc<Tensor<half::f16>>>,
    /// Same staging contract for e4m3 pools (cutile_cast_f32_e4m3).
    e4m3_stage: Option<Arc<Tensor<u8>>>,
    /// Zero-padded f32 staging for the d2d_into_pool cast path when
    /// num_elems is not a CAST_B multiple (kv_dim-512 models, odd token
    /// counts).  See [`Self::padded_cast_src`].
    f32_stage: Option<Arc<Tensor<f32>>>,
    /// Pinned pre-faulted D2H staging for the mirror paths
    /// (`sync_host_from_device` + the `append_device` fallback) — the
    /// #70 rung-2 conversion: a pageable D2H into fresh anon memory
    /// wedges on the GB10s from ~512 KiB (org#12) and the mirror prefix
    /// reaches 4-64 MiB at real contexts.  Byte-typed, grows
    /// geometrically to the max download, reused across layers and
    /// calls (the `e87100d7` pattern).
    d2h_staging: std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<u8>>>,
}

// SAFETY: Tensor<f32> and Stream hold raw CUDA pointers but tempura uses a
// single-threaded inference path per model instance.
unsafe impl Send for CutileKvCache {}
unsafe impl Sync for CutileKvCache {}

impl CutileKvCache {
    /// Effective (slot count, kv_dim) for a config. Every arch but
    /// Gemma-4 is (num_layers, n_kv*head_dim). Gemma-4: only own-KV
    /// layers get a slot, and the pool runs the MAX head dim -- SWA-layer
    /// K/V rows are zero-padded from head_dim_swa up to head_dim_full so
    /// every slot shares one stride (a 256-in-512 layout; the padded tail
    /// contributes 0 to every dot product, V tails read back as zeros).
    pub fn effective_dims(config: &ModelConfig) -> (usize, usize) {
        match &config.gemma4 {
            Some(g4) => {
                let hd = g4.head_dim_swa.max(g4.head_dim_full);
                (config.kv_cache_slot_count(), config.num_kv_heads * hd)
            }
            None => {
                // MLA (deepseek2): ONE shared latent row per token,
                // MQA-shaped (1 kv head x cache_dim). The paged flash
                // attention tiles must be pow2, so the pool row is padded
                // up from cache_dim (576 -> 1024 on V2-Lite); the padded
                // tail contributes exact zeros to every dot product (see
                // forward_mla). V is the latent PREFIX of the K row -- the
                // v1 GPU path duplicates the write (V := K); a K-only pool
                // with V views is the recorded follow-up.
                if let Some(mla) = &config.mla {
                    let mut hd = 1usize;
                    while hd < mla.cache_dim() {
                        hd *= 2;
                    }
                    (config.num_layers, hd)
                } else {
                    (config.num_layers, config.num_kv_heads * config.head_dim)
                }
            }
        }
    }

    /// Allocate host mirrors and GPU flat tensors for all layers.
    ///
    /// `stream` must be the same CUDA stream used by the matmul / attention
    /// kernels so that GPU operations are sequenced correctly.
    pub fn new(config: &ModelConfig, stream: Arc<Stream>) -> Result<Self, KernelError> {
        let (n_slots, kv_dim) = Self::effective_dims(config);
        // Gemma-4 keeps NO host mirrors: the GPU forward always attends on
        // device (the padded dual-head-dim pool has no host-attention
        // fallback); allocating max_seq_len-sized mirrors would cost GBs.
        let layer_size = if config.gemma4.is_some() || config.mla.is_some() {
            0
        } else {
            config.max_seq_len * kv_dim
        };
        let k_host = (0..n_slots).map(|_| vec![0.0f32; layer_size]).collect();
        let v_host = (0..n_slots).map(|_| vec![0.0f32; layer_size]).collect();

        let gpu_max_seq_len = config.max_seq_len.min(GPU_KV_MAX_SEQ_LEN);
        let gpu_layer_size = gpu_max_seq_len * kv_dim;

        let mut k_device: Vec<Arc<Tensor<f32>>> = Vec::with_capacity(n_slots);
        let mut v_device: Vec<Arc<Tensor<f32>>> = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let k_t: Arc<Tensor<f32>> = api::zeros::<f32>(&[gpu_layer_size])
                .sync_on(&stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into();
            let v_t: Arc<Tensor<f32>> = api::zeros::<f32>(&[gpu_layer_size])
                .sync_on(&stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into();
            k_device.push(k_t);
            v_device.push(v_t);
        }

        Ok(Self {
            k_host,
            v_host,
            seq_len: 0,
            n_layers: n_slots,
            kv_dim,
            max_seq_len: config.max_seq_len,
            stream,
            k_device: LayerTensors::F32(k_device),
            v_device: LayerTensors::F32(v_device),
            v_views_k: config.mla.is_some()
                && std::env::var("TEMPURA_NO_KV_KVIEW").as_deref() != Ok("1"),
            f16_stage: None,
            e4m3_stage: None,
            f32_stage: None,
            d2h_staging: std::cell::RefCell::new(None),
            gpu_max_seq_len,
            host_stale: false,
            block_table_dev: None,
            swap_checksum: None,
            kv_len_dev: None,
            pool: None,
            base_page: 0,
            run_pages: 0,
            capacity_gen: 0,
        })
    }

    /// Pages `new_pooled`/`ensure_capacity` add on top of the requested
    /// run size so a fresh sequence does not realloc on its second chunk.
    /// Pool creators MUST size the pool for this headroom or the initial
    /// allocation fails with "KV pool exhausted" even though the pool
    /// holds the requested token count.
    pub const GROWTH_HEADROOM_PAGES: usize = 16;

    /// Pooled mode: hold a run of `initial_tokens` (rounded up to pages,
    /// with growth headroom) from a shared [`GpuKvPagePool`].
    ///
    /// `k_device`/`v_device` point at the pool tensors; `gpu_max_seq_len`
    /// is the RUN capacity and grows via [`Self::ensure_capacity`].  The
    /// host mirrors stay at `max_seq_len` (unchanged semantics).  See the
    /// `pool` field docs for the single-client base-0 invariant.
    pub fn new_pooled(
        config: &ModelConfig,
        pool: Arc<std::sync::Mutex<GpuKvPagePool>>,
        initial_tokens: usize,
        stream: Arc<Stream>,
    ) -> Result<Self, KernelError> {
        let (n_slots, kv_dim) = Self::effective_dims(config);
        // Gemma-4: no host mirrors (see `new`).
        let layer_size = if config.gemma4.is_some() || config.mla.is_some() {
            0
        } else {
            config.max_seq_len * kv_dim
        };
        let k_host = (0..n_slots).map(|_| vec![0.0f32; layer_size]).collect();
        let v_host = (0..n_slots).map(|_| vec![0.0f32; layer_size]).collect();

        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        let need_pages = initial_tokens.div_ceil(block_size);
        // Growth headroom: at least +256 tokens so a fresh sequence does
        // not realloc on its second chunk.
        let alloc_pages =
            need_pages.max(initial_tokens.div_ceil(block_size) + Self::GROWTH_HEADROOM_PAGES);
        let (base_page, run_pages, k_device, v_device, gpu_max_seq_len) = {
            let mut p = pool
                .lock()
                .map_err(|_| KernelError::InvalidConfig("pool mutex poisoned".into()))?;
            let run = p
                .alloc_pages_from_largest(alloc_pages)
                .ok_or_else(|| KernelError::InvalidConfig("KV pool exhausted".into()))?;
            let (k_device, v_device) = match p.dtype() {
                KvDtype::F16 => (
                    LayerTensors::F16(p.k_pool_tensors_f16()),
                    LayerTensors::F16(p.v_pool_tensors_f16()),
                ),
                KvDtype::E4M3 => (
                    LayerTensors::E4M3(p.k_pool_tensors_e4m3()),
                    LayerTensors::E4M3(p.v_pool_tensors_e4m3()),
                ),
                KvDtype::F32 => (
                    LayerTensors::F32(p.k_pool_tensors()),
                    LayerTensors::F32(p.v_pool_tensors()),
                ),
            };
            (
                run.start,
                run.pages,
                k_device,
                v_device,
                run.pages * block_size,
            )
        };

        Ok(Self {
            k_host,
            v_host,
            seq_len: 0,
            n_layers: n_slots,
            kv_dim,
            max_seq_len: config.max_seq_len,
            stream,
            k_device,
            v_device,
            v_views_k: config.mla.is_some()
                && std::env::var("TEMPURA_NO_KV_KVIEW").as_deref() != Ok("1"),
            gpu_max_seq_len,
            host_stale: false,
            block_table_dev: None,
            swap_checksum: None,
            kv_len_dev: None,
            f16_stage: None,
            e4m3_stage: None,
            f32_stage: None,
            d2h_staging: std::cell::RefCell::new(None),
            pool: Some(pool),
            base_page,
            run_pages,
            capacity_gen: 0,
        })
    }

    /// Token capacity of the current run (pooled mode; 0 = dedicated).
    pub fn run_pages(&self) -> usize {
        self.run_pages
    }

    /// True when the DEVICE run holds the live prefix (pooled: pages
    /// allocated; dedicated: owned tensors).  False after `swap_out`
    /// -- the prefix then lives only in the host mirror and any device
    /// snapshot would read freed pages.
    pub fn device_run_resident(&self) -> bool {
        self.pool.is_none() || self.run_pages > 0
    }

    /// Bytes a relocation (growth-realloc or compaction move) must copy
    /// for this cache: the LIVE PREFIX (seq_len tokens) across all
    /// layers, K and V, at the pool's storage width.  The compaction
    /// planner's cost metric (the engine's copy budget knob).
    pub fn live_copy_bytes(&self) -> usize {
        self.n_layers * 2 * self.seq_len * self.kv_dim * self.k_device.elem_size()
    }

    /// Pages free in the shared pool (None = dedicated mode).  Lets the
    /// scheduler check swap-in headroom before attempting it.
    pub fn pool_free_pages(&self) -> Option<usize> {
        self.pool
            .as_ref()
            .and_then(|p| p.lock().ok().map(|p| p.free_pages()))
    }

    /// Pages a run must hold to cover `tokens` (page granularity).
    pub fn pages_for_tokens(tokens: usize) -> usize {
        tokens.div_ceil(tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE)
    }

    pub fn base_page(&self) -> usize {
        self.base_page
    }

    /// Byte offset of the run's token 0 within the pool tensors (0 in
    /// dedicated mode).
    fn kv_base_byte_offset(&self) -> u64 {
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        (self.base_page * block_size * self.kv_dim) as u64 * self.k_device.elem_size() as u64
    }

    /// Grow the run to hold at least `tokens` tokens (pooled mode only).
    ///
    /// Extends in place when the adjacent pages are free (keeps baked
    /// CUDA-graph pointers stable); otherwise reallocates (D2D copy of
    /// the live prefix per layer, free the old run -- callers' captured
    /// graphs detect the pointer change and re-capture).  Growth uses a
    /// 2x factor to amortize.
    pub fn ensure_capacity(&mut self, tokens: usize) -> Result<(), KernelError> {
        self.try_ensure_capacity(tokens).map_err(|e| match e {
            EnsureCapacityError::Exhausted(_) => {
                KernelError::InvalidConfig("KV pool exhausted on growth".into())
            }
            EnsureCapacityError::Kernel(e) => e,
        })
    }

    /// [`Self::ensure_capacity`] with a recoverable error: on pool
    /// exhaustion returns the pages needed and the pages free, so the
    /// caller (the batch scheduler) can pick a swap victim and retry.
    pub fn try_ensure_capacity(&mut self, tokens: usize) -> Result<(), EnsureCapacityError> {
        let Some(pool_arc) = self.pool.clone() else {
            return Ok(());
        };
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        let need_pages = tokens.div_ceil(block_size);
        if need_pages <= self.run_pages {
            return Ok(());
        }
        let mut pool = pool_arc.lock().map_err(|_| {
            EnsureCapacityError::Exhausted(PoolExhausted {
                need_pages,
                free_pages: 0,
                largest_free_run: 0,
            })
        })?;
        // Headroom: 2x the current run, at least +256 tokens --
        // BEST-EFFORT.  The target is capped at the whole pool and, on
        // allocation failure, retried at the EXACT need: the 2x policy
        // alone livelocked (a run past half the pool demanded more
        // pages than the pool HAS -- no number of evictions could ever
        // satisfy it; the 2026-12-08d swap-thrash, 3943 deferrals with
        // zero progress).
        let target_pages = need_pages
            .max(self.run_pages * 2)
            .max(need_pages + 256 / block_size)
            .min(pool.total_pages().max(need_pages));
        let extended = if pool.try_extend_run(self.base_page, self.run_pages, target_pages) {
            Some(target_pages)
        } else if target_pages > need_pages
            && pool.try_extend_run(self.base_page, self.run_pages, need_pages)
        {
            Some(need_pages)
        } else {
            None
        };
        if let Some(new_pages) = extended {
            self.run_pages = new_pages;
            self.gpu_max_seq_len = new_pages * block_size;
            self.capacity_gen += 1;
            // The cached block table covers the OLD capacity (it is
            // built lazily from gpu_max_seq_len at first use) -- drop
            // it so the next paged attention call rebuilds it at the
            // new size.  (Found by long-ctx ppl: the stale 48-entry
            // table made the kernel read OOB page ids -> ppl 2718.)
            self.block_table_dev = None;
            return Ok(());
        }
        // Reallocate: alloc a bigger run, copy the live prefix, free old.
        // Target first (amortized growth), then the EXACT need -- the
        // headroom is best-effort, only the raw page count is required.
        // Worst-fit placement (from the largest free run): anti-
        // fragmentation for the serving pool.
        let new_run = pool
            .alloc_pages_from_largest(target_pages)
            .or_else(|| {
                if target_pages > need_pages {
                    pool.alloc_pages_from_largest(need_pages)
                } else {
                    None
                }
            })
            .ok_or_else(|| {
                EnsureCapacityError::Exhausted(PoolExhausted {
                    need_pages,
                    free_pages: pool.free_pages(),
                    largest_free_run: pool.largest_free_run(),
                })
            })?;
        let old_base = self.base_page;
        self.d2d_move_live_prefix(old_base, new_run.start)
            .map_err(EnsureCapacityError::Kernel)?;
        pool.free_pages_alloc(crate::gpu_page_pool::Run {
            start: old_base,
            pages: self.run_pages,
        });
        self.base_page = new_run.start;
        self.run_pages = new_run.pages;
        self.gpu_max_seq_len = new_run.pages * block_size;
        self.capacity_gen += 1;
        // The block table contents changed (new base) -- drop the cached
        // device table so the next paged attention call rebuilds it.
        self.block_table_dev = None;
        Ok(())
    }

    /// Stream-ordered D2D move of this run's LIVE PREFIX (seq_len
    /// tokens) from pool offset `from_base` to `to_base` (per layer, K
    /// and V).  Shared by the growth realloc arm of
    /// [`Self::try_ensure_capacity`] and the compaction relocation
    /// [`Self::relocate_to`] -- the bytes are identical, only the
    /// destination changes.
    fn d2d_move_live_prefix(&self, from_base: usize, to_base: usize) -> Result<(), KernelError> {
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        let elem = self.k_device.elem_size() as u64;
        let live_elems = self.seq_len * self.kv_dim;
        for layer in 0..self.n_layers {
            let k_src =
                self.k_device.ptr(layer) + (from_base * block_size * self.kv_dim) as u64 * elem;
            let v_src =
                self.v_device.ptr(layer) + (from_base * block_size * self.kv_dim) as u64 * elem;
            let k_dst =
                self.k_device.ptr(layer) + (to_base * block_size * self.kv_dim) as u64 * elem;
            let v_dst =
                self.v_device.ptr(layer) + (to_base * block_size * self.kv_dim) as u64 * elem;
            if live_elems > 0 {
                let copy = |dst: u64, src: u64| -> Result<(), KernelError> {
                    let r = match self.k_device.kv_dtype() {
                        KvDtype::F16 => unsafe {
                            cuda_core::memcpy_dtod_async::<half::f16>(
                                dst,
                                src,
                                live_elems,
                                &self.stream,
                            )
                        },
                        KvDtype::E4M3 => unsafe {
                            cuda_core::memcpy_dtod_async::<u8>(dst, src, live_elems, &self.stream)
                        },
                        KvDtype::F32 => unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(dst, src, live_elems, &self.stream)
                        },
                    };
                    r.map_err(|e| KernelError::InvalidConfig(e.to_string()))
                };
                copy(k_dst, k_src)?;
                copy(v_dst, v_src)?;
            }
        }
        Ok(())
    }

    /// COMPACTION RELOCATION (2026-12-10, the livelock round's
    /// structural follow-up): move this run to the already-reserved
    /// `target` run (allocated from the pool via
    /// [`GpuKvPagePool::alloc_pages_exact`] from a
    /// [`GpuKvPagePool::plan_compaction`] plan).  The D2D copies are
    /// STREAM-ORDERED behind every prior attention/read of the old
    /// pages and ahead of every later use of the new pages, and the
    /// engine performs the whole relocation between forwards -- no
    /// kernel ever observes a half-moved run.  `target.pages` MUST be
    /// >= the current `run_pages` (the plan only builds such targets:
    /// the destination hole fit the whole victim).
    pub fn relocate_to(&mut self, target: crate::gpu_page_pool::Run) -> Result<(), KernelError> {
        let Some(pool_arc) = self.pool.clone() else {
            return Err(KernelError::InvalidConfig(
                "relocate_to on a dedicated (non-pooled) cache".into(),
            ));
        };
        assert!(
            target.pages >= self.run_pages,
            "compaction target must hold the whole run"
        );
        let old_base = self.base_page;
        self.d2d_move_live_prefix(old_base, target.start)?;
        {
            let mut pool = pool_arc
                .lock()
                .map_err(|_| KernelError::InvalidConfig("pool mutex poisoned".into()))?;
            pool.free_pages_alloc(crate::gpu_page_pool::Run {
                start: old_base,
                pages: self.run_pages,
            });
        }
        self.base_page = target.start;
        self.run_pages = target.pages;
        self.gpu_max_seq_len =
            target.pages * tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        self.capacity_gen += 1;
        // Same transitions as the growth realloc arm: the block table
        // contents changed (new base) and captured graphs must
        // re-capture (capacity_gen).
        self.block_table_dev = None;
        Ok(())
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Whether V is a view of K (the MLA K-only latent pool). When true the
    /// device-offset scatter append writes only the K row.
    pub fn v_views_k(&self) -> bool {
        self.v_views_k
    }

    /// Device base pointer of layer `layer`'s K pool rows (the byte offset of
    /// row 0 of this run) -- the destination base for the device-offset
    /// scatter-write append (CUDA-graph capture: the write offset is read
    /// from device memory at execution time).
    pub fn pool_row_base(&self, layer: usize) -> cuda_core::sys::CUdeviceptr {
        self.k_device.ptr(layer) + self.kv_base_byte_offset()
    }

    /// [`Self::pool_row_base`] for the V pool (the hybrid attention path's
    /// device-offset scatter append -- K and V are separate pools there).
    pub fn pool_row_base_v(&self, layer: usize) -> cuda_core::sys::CUdeviceptr {
        self.v_device.ptr(layer) + self.kv_base_byte_offset()
    }

    /// The persistent device kv_len scalar tensor (created by
    /// `paged_attn_inputs`; `None` before the first call).
    pub fn kv_len_dev_tensor(&self) -> Option<Arc<Tensor<i32>>> {
        self.kv_len_dev.clone()
    }

    /// The persistent affine block-table tensor (created by
    /// `paged_attn_inputs`; `None` before the first call).
    pub fn block_table_tensor(&self) -> Option<Arc<Tensor<i32>>> {
        self.block_table_dev.clone()
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Returns `true` if the GPU-resident KV cache is available and has capacity
    /// for the current sequence position.
    pub fn has_device_kv(&self) -> bool {
        match &self.pool {
            None => self.gpu_max_seq_len > 0 && self.seq_len < self.gpu_max_seq_len,
            // Pooled: the run can grow into free pool pages (the growth
            // happens inside the append; this gate must see the POTENTIAL,
            // not the current run size -- found via long-ctx ppl 2026-11-12:
            // the initial 768-token run made every long prefill fall to the
            // host-staged path before any growth could happen).
            Some(pool) => match pool.lock() {
                Ok(p) => {
                    self.seq_len < self.gpu_max_seq_len
                        || p.free_pages() > 0
                        || p.allocated_pages() == 0
                }
                Err(_) => false,
            },
        }
    }

    /// Returns `true` if `append_device_gpu_only` can accept `n` new tokens
    /// without exceeding the GPU cache capacity.  Unlike `has_device_kv`
    /// (which only guarantees room for one more token), this covers multi-
    /// token prefill chunks.
    pub fn can_append_device(&self, n: usize) -> bool {
        match &self.pool {
            None => self.gpu_max_seq_len > 0 && self.seq_len + n <= self.gpu_max_seq_len,
            // Pooled: growable while the pool has (or can free) enough
            // pages for the post-append length.
            Some(pool) => match pool.lock() {
                Ok(p) => {
                    let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
                    let need_pages = (self.seq_len + n).div_ceil(block_size);
                    need_pages <= self.run_pages + p.free_pages()
                }
                Err(_) => false,
            },
        }
    }

    /// Write `num_new_tokens` K/V rows into the host mirror at the current
    /// sequence position for `layer`.
    ///
    /// `k_new` and `v_new` are flat host slices of length
    /// `num_new_tokens * kv_dim`.
    pub fn append_host(
        &mut self,
        layer: usize,
        k_new: &[f32],
        v_new: &[f32],
        num_new_tokens: usize,
    ) {
        let stride = self.kv_dim;
        let dst = self.seq_len * stride;
        let src_len = num_new_tokens * stride;
        self.k_host[layer][dst..dst + src_len].copy_from_slice(&k_new[..src_len]);
        self.v_host[layer][dst..dst + src_len].copy_from_slice(&v_new[..src_len]);
    }

    /// Append `num_new_tokens` K/V tokens from device tensors for `layer`.
    ///
    /// Updates both the host mirror (via D->H) and the flat GPU tensor (via
    /// async D->D `cuMemcpyDtoDAsync`).  Callers must follow with
    /// `advance(num_new_tokens)` after processing all layers.
    ///
    /// `k_new` must hold `num_new_tokens * kv_dim` elements in the same
    /// interleaved layout as the host mirror.
    ///
    /// The D->D copies are enqueued on the cache stream and complete before any
    /// subsequent operation on the same stream, so no explicit sync is needed
    /// between `append_device` and downstream GPU operations.
    pub fn append_device(
        &mut self,
        layer: usize,
        k_new: &Arc<Tensor<f32>>,
        v_new: &Arc<Tensor<f32>>,
        num_new_tokens: usize,
    ) -> Result<(), KernelError> {
        // Update host mirror (D->H) through the pinned pre-faulted staging
        // (the #70 rung-2 conversion): the prefill-fallback arm downloads
        // chunk * kv_dim * 4 bytes per K/V -- 2 MiB each at a 512-token
        // chunk, the org#12 never-completes band; decode's 4-KiB append
        // is clean by size but rides the same path for uniformity.
        let (k_host_new, v_host_new) = {
            let stream = &self.stream;
            let staging_cell = &self.d2h_staging;
            let download = |t: &Arc<Tensor<f32>>| -> Result<Vec<f32>, KernelError> {
                let n_bytes = t.size() * std::mem::size_of::<f32>();
                let staging = Self::d2h_pinned(
                    stream,
                    staging_cell,
                    t.device_pointer().cu_deviceptr(),
                    n_bytes,
                )?;
                let bytes = &staging.as_ref().expect("kv pinned D2H staging").as_slice()[..n_bytes];
                Ok(bytemuck::cast_slice::<u8, f32>(bytes).to_vec())
            };
            (download(k_new)?, download(v_new)?)
        };
        self.append_host(layer, &k_host_new, &v_host_new, num_new_tokens);

        // GPU D->D: copy k_new/v_new into the flat GPU cache at the current
        // sequence offset.  One copy per K and one per V (not per head).
        // The GPU layout matches the host: [seq, kv_dim] interleaved.
        // Pooled mode grows the run instead of silently skipping.
        if self.pool.is_some() {
            self.ensure_capacity(self.seq_len + num_new_tokens)?;
        }
        if self.seq_len + num_new_tokens > self.gpu_max_seq_len {
            return Ok(());
        }

        let num_elems = num_new_tokens * self.kv_dim;
        self.d2d_into_pool(layer, k_new, v_new, num_elems)?;

        Ok(())
    }

    /// Copy `num_elems` f32 K/V elements into the pool at the current
    /// offset (dtype-aware): f32 pools take a straight D2D; f16/e4m3
    /// pools cast through the staging tensor first
    /// (cutile_cast_f32_f16 / cutile_cast_f32_e4m3).
    /// Zero-padded f32 staging for the cast path in [`Self::d2d_into_pool`]:
    /// D2D `num_elems` elements from `src` into a cached `n_pad`-sized
    /// buffer.  The (possibly stale) pad tail is cast but never copied
    /// into the pool -- only `num_elems` elements are.
    fn padded_cast_src(
        &mut self,
        src: &Arc<Tensor<f32>>,
        num_elems: usize,
        n_pad: usize,
    ) -> Result<Arc<Tensor<f32>>, KernelError> {
        let st = match self.f32_stage.take() {
            Some(t) if t.size() == n_pad => t,
            _ => Arc::new(
                api::zeros::<f32>(&[n_pad])
                    .sync_on(&self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    .into(),
            ),
        };
        unsafe {
            cuda_core::memcpy_dtod_async::<f32>(
                st.device_pointer().cu_deviceptr(),
                src.device_pointer().cu_deviceptr(),
                num_elems,
                &self.stream,
            )
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }
        self.f32_stage = Some(Arc::clone(&st));
        Ok(st)
    }

    fn d2d_into_pool(
        &mut self,
        layer: usize,
        k_new: &Arc<Tensor<f32>>,
        v_new: &Arc<Tensor<f32>>,
        num_elems: usize,
    ) -> Result<(), KernelError> {
        use cuda_core::sys::CUdeviceptr;

        let offset_elems = self.seq_len * self.kv_dim;
        let elem = self.k_device.elem_size() as u64;
        let base_off = self.kv_base_byte_offset();

        if self.k_device.kv_dtype() == KvDtype::F32 {
            let k_src: CUdeviceptr = k_new.device_pointer().cu_deviceptr();
            let v_src: CUdeviceptr = v_new.device_pointer().cu_deviceptr();
            let k_dst: CUdeviceptr =
                self.k_device.ptr(layer) + base_off + offset_elems as u64 * elem;
            let v_dst: CUdeviceptr =
                self.v_device.ptr(layer) + base_off + offset_elems as u64 * elem;
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(k_dst, k_src, num_elems, &self.stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
                // MLA K-only pool: V is a view of K -- the duplicate V
                // write is skipped (the attention reads V only through
                // the latent prefix of the K row).
                if !self.v_views_k {
                    cuda_core::memcpy_dtod_async::<f32>(v_dst, v_src, num_elems, &self.stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
                }
            }
            return Ok(());
        }

        // f16 / e4m3 pools: cast each source through the staging tensor,
        // then D2D the cast result into the pool.  The cast is
        // stream-ordered before the D2D; the staging is reused across
        // calls (exact-size per use).
        let n_pad = num_elems.div_ceil(tempura_kernels::cutile_elementwise::CAST_B)
            * tempura_kernels::cutile_elementwise::CAST_B;
        // The cast grid pads n up to CAST_B and the kernel validates the
        // SRC against n_pad: a src sized exactly num_elems fails when
        // num_elems is not a CAST_B multiple (kv_dim-512 models with odd
        // token counts -- e.g. the Llama-3.2-1B draft; kv_dim-1024 targets
        // are always multiples).  Route such srcs through a zero-padded
        // f32 staging D2D first; the stale pad tail is never copied out
        // into the pool (only num_elems elements are).
        let pad_needed = num_elems % tempura_kernels::cutile_elementwise::CAST_B != 0;
        let is_e4m3 = self.k_device.kv_dtype() == KvDtype::E4M3;
        if is_e4m3 {
            let mut stage = match self.e4m3_stage.take() {
                Some(t) if t.size() == n_pad => t,
                _ => Arc::new(
                    api::zeros::<u8>(&[n_pad])
                        .sync_on(&self.stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                        .into(),
                ),
            };
            // MLA K-only pool: V is a view of K -- skip the V cast+copy.
            let srcs: &[&Arc<Tensor<f32>>] = if self.v_views_k {
                &[k_new]
            } else {
                &[k_new, v_new]
            };
            for src in srcs {
                let cast_src = if pad_needed && src.size() < n_pad {
                    self.padded_cast_src(src, num_elems, n_pad)?
                } else {
                    Arc::clone(src)
                };
                stage = tempura_kernels::cutile_elementwise::cast_f32_to_e4m3_dev(
                    &cast_src,
                    stage,
                    num_elems,
                    &self.stream,
                )
                .map_err(|e| {
                    KernelError::InvalidConfig(format!(
                        "d2d_into_pool e4m3 cast ({}): layer={layer} seq_len={} kv_dim={} \
                         num_elems={num_elems} src_size={} err={e:?}",
                        if Arc::ptr_eq(src, k_new) { "K" } else { "V" },
                        self.seq_len,
                        self.kv_dim,
                        src.size(),
                    ))
                })?;
                let dst: CUdeviceptr = if Arc::ptr_eq(src, k_new) {
                    self.k_device.ptr(layer)
                } else {
                    self.v_device.ptr(layer)
                } + base_off
                    + offset_elems as u64 * elem;
                unsafe {
                    cuda_core::memcpy_dtod_async::<u8>(
                        dst,
                        stage.device_pointer().cu_deviceptr(),
                        num_elems,
                        &self.stream,
                    )
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
                }
            }
            self.e4m3_stage = Some(stage);
        } else {
            let mut stage = match self.f16_stage.take() {
                Some(t) if t.size() == n_pad => t,
                _ => Arc::new(
                    api::zeros::<half::f16>(&[n_pad])
                        .sync_on(&self.stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                        .into(),
                ),
            };
            // MLA K-only pool: V is a view of K -- skip the V cast+copy.
            let srcs: &[&Arc<Tensor<f32>>] = if self.v_views_k {
                &[k_new]
            } else {
                &[k_new, v_new]
            };
            for src in srcs {
                let cast_src = if pad_needed && src.size() < n_pad {
                    self.padded_cast_src(src, num_elems, n_pad)?
                } else {
                    Arc::clone(src)
                };
                stage = tempura_kernels::cutile_elementwise::cast_f32_to_f16_dev(
                    &cast_src,
                    stage,
                    num_elems,
                    &self.stream,
                )
                .map_err(|e| {
                    KernelError::InvalidConfig(format!(
                        "d2d_into_pool f16 cast ({}): layer={layer} seq_len={} kv_dim={} \
                         num_elems={num_elems} src_size={} err={e:?}",
                        if Arc::ptr_eq(src, k_new) { "K" } else { "V" },
                        self.seq_len,
                        self.kv_dim,
                        src.size(),
                    ))
                })?;
                let dst: CUdeviceptr = if Arc::ptr_eq(src, k_new) {
                    self.k_device.ptr(layer)
                } else {
                    self.v_device.ptr(layer)
                } + base_off
                    + offset_elems as u64 * elem;
                unsafe {
                    cuda_core::memcpy_dtod_async::<half::f16>(
                        dst,
                        stage.device_pointer().cu_deviceptr(),
                        num_elems,
                        &self.stream,
                    )
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
                }
            }
            self.f16_stage = Some(stage);
        }
        Ok(())
    }

    /// Returns `true` if the host mirror is stale (i.e., `append_device_gpu_only`
    /// has been called since the last `sync_host_from_device`).
    pub fn is_host_stale(&self) -> bool {
        self.host_stale
    }

    /// GPU-only KV append: skips the D->H host-mirror update entirely.
    ///
    /// For GPU decode paths where attention runs entirely on device, the host
    /// mirror is never read -- maintaining it burns 2 x n_layers D->H sync calls
    /// (one per K, one per V per layer) per decode token, ~56 blocking transfers
    /// for a 28-layer model.  Skipping the D->H update eliminates these.
    ///
    /// The host mirror becomes stale.  Callers MUST call `sync_host_from_device`
    /// before switching to the CPU attention fallback (long-context or prefill).
    pub fn append_device_gpu_only(
        &mut self,
        layer: usize,
        k_new: &Arc<Tensor<f32>>,
        v_new: &Arc<Tensor<f32>>,
        num_new_tokens: usize,
    ) -> Result<(), KernelError> {
        use cuda_core::sys::CUdeviceptr;

        // Pooled mode grows the run instead of silently skipping.
        if self.pool.is_some() {
            self.ensure_capacity(self.seq_len + num_new_tokens)?;
        }
        if self.seq_len + num_new_tokens > self.gpu_max_seq_len {
            return Ok(());
        }

        let num_elems = num_new_tokens * self.kv_dim;
        self.d2d_into_pool(layer, k_new, v_new, num_elems)?;

        self.host_stale = true;
        Ok(())
    }

    /// One DtoHAsync into page-locked, pre-faulted host memory, stream
    /// sync -- the pinned mirror-download primitive (the `e87100d7` /
    /// `download_pinned` pattern, #70 rung 2).  Returns the staging
    /// buffer borrowed; the caller reads `as_slice()[..n_bytes]` and
    /// converts/copy-out.  Byte-identical to the pageable download,
    /// different staging.  An associated fn (not `&self`) so callers
    /// can hold it alongside disjoint `&mut` field borrows.
    fn d2h_pinned<'a>(
        stream: &Arc<Stream>,
        staging_cell: &'a std::cell::RefCell<Option<cuda_core::PinnedHostBuffer<u8>>>,
        src: cuda_core::sys::CUdeviceptr,
        n_bytes: usize,
    ) -> Result<std::cell::RefMut<'a, Option<cuda_core::PinnedHostBuffer<u8>>>, KernelError> {
        let mut staging = staging_cell.borrow_mut();
        if staging.as_ref().map(|b| b.len() < n_bytes).unwrap_or(true) {
            let cur = staging.as_ref().map(|b| b.len()).unwrap_or(0);
            let new_len = cur.saturating_mul(2).max(n_bytes);
            let ctx = stream.context().clone();
            *staging = Some(
                cuda_core::PinnedHostBuffer::zeroed(&ctx, new_len).map_err(|e| {
                    KernelError::InvalidConfig(format!("kv pinned D2H staging alloc: {e}"))
                })?,
            );
        }
        let buf = staging.as_mut().expect("kv pinned D2H staging");
        unsafe {
            cuda_core::memcpy_dtoh_async::<u8>(buf.as_mut_ptr(), src, n_bytes, stream.cu_stream())
        }
        .map_err(|e| KernelError::InvalidConfig(format!("kv pinned D->H copy: {e}")))?;
        stream
            .synchronize()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(staging)
    }

    /// Rebuild the host mirror from the GPU cache for all layers up to `kv_len`.
    ///
    /// Must be called before switching to the CPU attention fallback after a
    /// sequence of `append_device_gpu_only` calls.  Performs one D->H copy per K
    /// and V per layer (blocking, on the shared CUDA stream).
    pub fn sync_host_from_device(&mut self, kv_len: usize) -> Result<(), KernelError> {
        // Fresh mirror = already device-truth for [0..seq_len): the
        // append paths maintain it (append_device's built-in D2H); only
        // the scatter-write (graph decode) paths mark it stale.  The
        // serving prefix-cache store calls this after every prefill --
        // skipping the redundant D2H (+ stream sync) kept the synthetic
        // repeated-prompt bench from paying a per-request tax.
        if !self.host_stale && kv_len <= self.seq_len {
            return Ok(());
        }
        let len = kv_len * self.kv_dim;
        if kv_len == 0 || kv_len > self.gpu_max_seq_len {
            return Ok(());
        }
        let base_off = self.kv_base_byte_offset();
        let elem = self.k_device.elem_size();
        let dtype = self.k_device.kv_dtype();
        // All three dtype arms download through the PINNED PRE-FAULTED
        // staging (the #70 rung-2 conversion: a pageable D2H into fresh
        // anon memory wedges on the GB10s from ~512 KiB and this
        // prefix reaches 4-64 MiB at real contexts).  f16/e4m3 pools
        // convert on the host via the SHARED e4m3/f16 helpers (the
        // DRAM-tier mirror stays f32 for now).
        let stream = &self.stream;
        let staging_cell = &self.d2h_staging;
        let n_bytes = len * elem;
        for layer in 0..self.n_layers {
            // Offset D2H (raw memcpy): pooled mode must NOT download the
            // whole pool tensor (to_host_vec) -- the pool can be tens of
            // GB while the live prefix is small.
            let k_src = self.k_device.ptr(layer) + base_off;
            let v_src = self.v_device.ptr(layer) + base_off;
            for (src, mirror) in [(k_src, &mut self.k_host), (v_src, &mut self.v_host)] {
                let staging = Self::d2h_pinned(stream, staging_cell, src, n_bytes)?;
                let bytes = &staging.as_ref().expect("kv pinned D2H staging").as_slice()[..n_bytes];
                match dtype {
                    KvDtype::F16 => {
                        let src16: &[u16] = bytemuck::cast_slice(bytes);
                        crate::kv_cache::f16_bits_to_f32_slice(src16, &mut mirror[layer][..len]);
                    }
                    KvDtype::E4M3 => {
                        let dst = &mut mirror[layer][..len];
                        for (d, &b) in dst.iter_mut().zip(bytes.iter()) {
                            *d = tempura_kernels::e4m3::e4m3_bits_to_f32(b);
                        }
                    }
                    KvDtype::F32 => {
                        let src32: &[f32] = bytemuck::cast_slice(bytes);
                        mirror[layer][..len].copy_from_slice(src32);
                    }
                }
            }
        }
        self.stream
            .synchronize()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        self.host_stale = false;
        Ok(())
    }

    /// Mark the host KV mirror as stale after a device-side scatter-write.
    ///
    /// Called when the scatter-write kernel updates the GPU cache directly
    /// (bypassing `append_device_gpu_only`).  The host mirror must be rebuilt
    /// via `sync_host_from_device` before any CPU attention fallback.
    pub fn mark_host_stale(&mut self) {
        self.host_stale = true;
    }

    /// Advance the sequence-length counter after all layers have been updated.
    pub fn advance(&mut self, n: usize) {
        self.seq_len += n;
        debug_assert!(self.seq_len <= self.max_seq_len);
    }

    /// Advance the host-side seq_len counter without submitting GPU work.
    ///
    /// Used by the Opt 5 single-capture CUDA graph path: on steps 2+, the GPU
    /// KV append runs inside the cached graph, but the host counter must still
    /// be incremented so subsequent host-side seq_len queries are correct.
    pub fn advance_host_seq_len(&mut self, n: usize) {
        self.seq_len += n;
        debug_assert!(self.seq_len <= self.max_seq_len);
    }

    /// Roll back the KV cache to `target_seq_len` without touching device memory.
    ///
    /// The K/V data at positions >= target_seq_len remains in device memory but is
    /// considered logically overwritten on the next append.  This is safe because
    /// `append_device_gpu_only` always writes at `seq_len` (which we reset here),
    /// so subsequent appends will overwrite the stale positions.
    ///
    /// Used by speculative decoding to discard rejected draft tokens.
    pub fn rollback(&mut self, target_seq_len: usize) {
        debug_assert!(target_seq_len <= self.seq_len, "rollback target > seq_len");
        self.seq_len = target_seq_len;
        self.host_stale = true;
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.host_stale = false;
    }

    /// Speculative-decode verification views over THIS run (greedy spec
    /// verify): `seq_lens.len()` lightweight handles that all address the
    /// SAME pool run, with view r reporting `seq_lens[r]` -- so the batch
    /// decode path derives per-row KV write offsets (`seq_lens[r]`) and
    /// attention lengths (`seq_lens[r] + 1`) that make the rows act as one
    /// sequence's consecutive positions (row r attends over exactly
    /// `base + r + 1` tokens -- causal verification of a draft block,
    /// computed with the decode-class kernels, per-row bit-identical to
    /// plain single-token decode).
    ///
    /// The views own NOTHING: `pool = None` makes `try_ensure_capacity` a
    /// no-op and `run_pages = 0` makes `Drop` a no-op -- the owner must
    /// `ensure_capacity(base + rows)` BEFORE the call and advance/rollback
    /// its own `seq_len` after.  Host mirrors are empty and `host_stale`
    /// is false: the batch decode path never reads them (device attention
    /// only), and a fresh view therefore never triggers a mirror sync.
    pub fn spec_row_views(&self, seq_lens: &[usize]) -> Vec<CutileKvCache> {
        seq_lens
            .iter()
            .map(|&sl| CutileKvCache {
                k_host: vec![Vec::new(); self.n_layers],
                v_host: vec![Vec::new(); self.n_layers],
                seq_len: sl,
                n_layers: self.n_layers,
                kv_dim: self.kv_dim,
                max_seq_len: self.max_seq_len,
                stream: Arc::clone(&self.stream),
                k_device: self.k_device.share(),
                v_device: self.v_device.share(),
                v_views_k: self.v_views_k,
                gpu_max_seq_len: self.gpu_max_seq_len,
                host_stale: false,
                pool: None,
                base_page: self.base_page,
                run_pages: 0,
                capacity_gen: self.capacity_gen,
                block_table_dev: None,
                swap_checksum: None,
                kv_len_dev: None,
                f16_stage: None,
                e4m3_stage: None,
                f32_stage: None,
                d2h_staging: std::cell::RefCell::new(None),
            })
            .collect()
    }

    /// Return host slices for the live K/V prefix (first `kv_len` tokens) for
    /// `layer`, directly from the host mirror.
    ///
    /// These slices can be passed to `CutileFlashAttention::forward` without
    /// any device upload.  Avoids the upload + immediate re-download cycle that
    /// occurs when calling `get_kv_device` followed by `forward_device`.
    pub fn get_kv_host_slices(&self, layer: usize, kv_len: usize) -> (&[f32], &[f32]) {
        let len = kv_len * self.kv_dim;
        (&self.k_host[layer][..len], &self.v_host[layer][..len])
    }

    /// Return the GPU tensor for K in `layer`.
    ///
    /// The tensor holds `gpu_max_seq_len * kv_dim` elements in interleaved
    /// layout `[gpu_max_seq_len, n_kv_heads, head_dim]`; only the first
    /// `seq_len * kv_dim` elements are valid.  Flash attention kernels receive
    /// `kv_len` as a runtime parameter and iterate only over valid positions.
    pub fn k_device(&self, layer: usize) -> Option<Arc<Tensor<f32>>> {
        self.k_device.f32_tensor(layer)
    }

    pub fn v_device(&self, layer: usize) -> Option<Arc<Tensor<f32>>> {
        self.v_device.f32_tensor(layer)
    }

    /// Return both K and V GPU device tensors for `layer`.
    ///
    /// Each tensor is flat `[gpu_max_seq_len * kv_dim]` in interleaved
    /// `[token, kv_head, head_dim]` layout.  Only the first `seq_len * kv_dim`
    /// elements are valid; the rest are zero-initialised.
    /// None for an f16 pool (callers must use the f16 kernels).
    pub fn kv_device_tensors(&self, layer: usize) -> Option<(Arc<Tensor<f32>>, Arc<Tensor<f32>>)> {
        // Single-client invariant (see the `pool` field docs): pooled
        // tensors are handed out only while the run sits at pool base.
        // A second pool client must make the raw-pointer call sites
        // base-offset aware first.
        debug_assert!(self.pool.is_none() || self.base_page == 0);
        Some((
            self.k_device.f32_tensor(layer)?,
            self.v_device.f32_tensor(layer)?,
        ))
    }

    /// Whether this cache's pool tensors hold f16 (p24 f16 serving pool).
    pub fn kv_f16(&self) -> bool {
        self.k_device.is_f16()
    }

    /// This cache's pool storage dtype.
    pub fn kv_dtype(&self) -> KvDtype {
        self.k_device.kv_dtype()
    }

    /// Whether this cache's pool tensors hold f32 (the only dtype the
    /// f32 attention/graph kernels can read).
    pub fn kv_f32(&self) -> bool {
        self.k_device.kv_dtype() == KvDtype::F32
    }

    /// Base-shifted raw K/V pointers for this cache's RUN (p20 4b-3):
    /// pool tensor base + run byte offset.  Multi-client batch paths use
    /// these; the whole-tensor `kv_device_tensors` pointers point at the
    /// POOL start and are only valid for base-0 runs.  Dtype-erased:
    /// f16 pools address f16 elements.
    pub fn kv_device_base_ptrs(&self, layer: usize) -> (u64, u64) {
        let off = self.kv_base_byte_offset();
        (
            self.k_device.ptr(layer) + off,
            self.v_device.ptr(layer) + off,
        )
    }

    /// The stream every engine-side device op on this cache rides -- the
    /// async prefix-store enqueues its D2H copies here so pool-page reuse
    /// later on the same stream cannot overtake them.
    pub fn snapshot_stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// Enqueue-only raw snapshot of the live prefix `[0..tokens)`: per
    /// layer, K then V, D2D-copied AS RAW POOL BITS into the DEVICE
    /// staging buffer `dst` (layout `[2 * n_layers][tokens * kv_dim]`
    /// elements of the pool dtype, tensor `t` at byte offset `t *
    /// tensor_bytes`).  Returns the per-tensor byte count.  NO
    /// synchronize: completion is observed by an event the CALLER
    /// records on [`Self::snapshot_stream`] after this returns.
    ///
    /// WHY a device-side staging D2D and not a direct D2H: the copies
    /// ride the ENGINE stream, so any same-stream work AFTER them --
    /// including the first decode step of the very request whose
    /// prefill just completed -- serializes behind the transfer.  An
    /// on-stream D2H of a ~100 MB snapshot stalls that step by the
    /// wire time (~6-10 ms -- the measured +2.5% wikitext residual);
    /// the D2D into a snapshotter-owned staging buffer pins the
    /// source bytes cheaply (~0.5-1 ms, then the pool pages are free
    /// for reuse while the background thread drains the D2H from the
    /// STABLE copy on its own non-blocking stream).
    pub fn enqueue_prefix_snapshot(
        &self,
        tokens: usize,
        dst: cuda_core::sys::CUdeviceptr,
        dst_bytes: usize,
    ) -> Result<usize, KernelError> {
        self.enqueue_prefix_snapshot_range(0, tokens, dst, dst_bytes)
    }

    /// Range variant of [`Self::enqueue_prefix_snapshot`]: the D2D
    /// covers `[start .. start + tokens)` of the live run (the
    /// block-granular store snapshots only the span beyond the deepest
    /// stored block; `start == 0` is the full-prefix original).
    pub fn enqueue_prefix_snapshot_range(
        &self,
        start: usize,
        tokens: usize,
        dst: cuda_core::sys::CUdeviceptr,
        dst_bytes: usize,
    ) -> Result<usize, KernelError> {
        let end = start
            .checked_add(tokens)
            .ok_or_else(|| KernelError::InvalidConfig("prefix snapshot: offset overflow".into()))?;
        if tokens == 0 || end > self.seq_len || end > self.gpu_max_seq_len {
            return Err(KernelError::InvalidConfig(
                "prefix snapshot: tokens out of range".into(),
            ));
        }
        let elem = self.k_device.elem_size();
        let src_off = (start * self.kv_dim) as u64 * elem as u64;
        let tensor_bytes = tokens * self.kv_dim * elem;
        let total = tensor_bytes * 2 * self.n_layers;
        if dst_bytes < total {
            return Err(KernelError::InvalidConfig(format!(
                "prefix snapshot: dst {dst_bytes} < needed {total}"
            )));
        }
        for layer in 0..self.n_layers {
            let (k_src, v_src) = self.kv_device_base_ptrs(layer);
            for (ti, src) in [
                (2 * layer, k_src + src_off),
                (2 * layer + 1, v_src + src_off),
            ] {
                unsafe {
                    let rc = cuda_core::sys::cuMemcpyDtoDAsync_v2(
                        dst + (ti * tensor_bytes) as cuda_core::sys::CUdeviceptr,
                        src,
                        tensor_bytes,
                        self.stream.cu_stream(),
                    );
                    if rc != 0 {
                        return Err(KernelError::InvalidConfig(format!(
                            "prefix snapshot D2D rc={rc}"
                        )));
                    }
                }
            }
        }
        Ok(tensor_bytes)
    }

    /// Inputs for the paged prefill attention kernel (p20): zero-copy
    /// rank-2 pool views, the identity block table, and the kv_len device
    /// scalar.  The kv_len VALUE is uploaded via async H2D on this call
    /// (stream-ordered before the launch that consumes it); the buffer
    /// pointer is allocated once and never changes, so captured CUDA
    /// graphs replay correctly as the cache grows.
    ///
    /// Pool view layout: `[-1, head_dim]` rows = `token * n_kv_heads +
    /// kv_head` (the same interleaved bytes as the rank-1 cache, viewed).
    /// Requires `head_dim` to divide `kv_dim` and `layer` to be valid.
    pub fn paged_attn_inputs(
        &mut self,
        layer: usize,
        head_dim: usize,
        kv_len: usize,
    ) -> Result<(PagedAttnViews, Arc<Tensor<i32>>, Arc<Tensor<i32>>), KernelError> {
        self.paged_attn_inputs_opt(layer, head_dim, kv_len, true)
    }

    /// [`Self::paged_attn_inputs`] WITHOUT the kv_len H->D write: returns the
    /// persistent scalar tensor for the CALLER to update (CUDA-graph decode
    /// capture -- a memcpy recorded inside the capture would replay the
    /// capture-time value; the graph wrapper writes the scalar BEFORE each
    /// replay instead). The block table / kv_len tensor are still created on
    /// first use (call the write variant once during warm-up).
    pub fn paged_attn_inputs_no_write(
        &mut self,
        layer: usize,
        head_dim: usize,
        kv_len: usize,
    ) -> Result<(PagedAttnViews, Arc<Tensor<i32>>, Arc<Tensor<i32>>), KernelError> {
        self.paged_attn_inputs_opt(layer, head_dim, kv_len, false)
    }

    fn paged_attn_inputs_opt(
        &mut self,
        layer: usize,
        head_dim: usize,
        kv_len: usize,
        write_kv_len: bool,
    ) -> Result<(PagedAttnViews, Arc<Tensor<i32>>, Arc<Tensor<i32>>), KernelError> {
        use cutile::tensor::Reshape;

        if head_dim == 0 || self.kv_dim % head_dim != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "paged_attn_inputs: head_dim {head_dim} must divide kv_dim {}",
                self.kv_dim
            )));
        }
        // View rows from the TENSOR's actual element count: in pooled
        // mode the tensor is the whole pool (bigger than the run).
        let tensor_elems = match &self.k_device {
            LayerTensors::F32(v) => v[layer]
                .shape()
                .iter()
                .map(|&d| d as usize)
                .product::<usize>(),
            LayerTensors::F16(v) => v[layer]
                .shape()
                .iter()
                .map(|&d| d as usize)
                .product::<usize>(),
            LayerTensors::E4M3(v) => v[layer]
                .shape()
                .iter()
                .map(|&d| d as usize)
                .product::<usize>(),
        };
        let rows = tensor_elems / head_dim;
        // MLA K-only pool: V is a view of K (the latent prefix).
        let v_views_k = self.v_views_k;
        let views = match &self.k_device {
            LayerTensors::F32(_) => PagedAttnViews::F32(
                self.k_device
                    .f32_tensor(layer)
                    .unwrap()
                    .reshape(&[rows, head_dim])
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
                if v_views_k {
                    self.k_device
                        .f32_tensor(layer)
                        .unwrap()
                        .reshape(&[rows, head_dim])
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                } else {
                    self.v_device
                        .f32_tensor(layer)
                        .unwrap()
                        .reshape(&[rows, head_dim])
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                },
            ),
            LayerTensors::F16(_) => PagedAttnViews::F16(
                self.k_device
                    .f16_tensor(layer)
                    .unwrap()
                    .reshape(&[rows, head_dim])
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
                if v_views_k {
                    self.k_device
                        .f16_tensor(layer)
                        .unwrap()
                        .reshape(&[rows, head_dim])
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                } else {
                    self.v_device
                        .f16_tensor(layer)
                        .unwrap()
                        .reshape(&[rows, head_dim])
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                },
            ),
            LayerTensors::E4M3(_) => PagedAttnViews::E4M3(
                self.k_device
                    .e4m3_tensor(layer)
                    .unwrap()
                    .reshape(&[rows, head_dim])
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
                if v_views_k {
                    self.k_device
                        .e4m3_tensor(layer)
                        .unwrap()
                        .reshape(&[rows, head_dim])
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                } else {
                    self.v_device
                        .e4m3_tensor(layer)
                        .unwrap()
                        .reshape(&[rows, head_dim])
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                },
            ),
        };

        // Affine table: block i of this run is physical page base+i.  The
        // identity table was only valid for base-0 runs -- with several
        // pooled sessions every non-base run attended to the FIRST run's
        // KV through it (identical mush across clients, found by the
        // p24 streaming A/B).
        if self.block_table_dev.is_none() {
            let max_blocks = self
                .gpu_max_seq_len
                .div_ceil(tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE);
            let table: Vec<i32> = (0..max_blocks)
                .map(|i| (self.base_page + i) as i32)
                .collect();
            let t = api::copy_host_vec_to_device(&Arc::new(table))
                .sync_on(&self.stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .reshape(&[max_blocks, 1])
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            self.block_table_dev = Some(Arc::new(t));
        }
        if self.kv_len_dev.is_none() {
            let t = api::copy_host_vec_to_device(&Arc::new(vec![kv_len as i32]))
                .sync_on(&self.stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            self.kv_len_dev = Some(Arc::new(t));
        }
        // Update the kv_len scalar: 4 bytes, async, execution-time read.
        let kv_len_i = kv_len as i32;
        let kv_len_dev = self.kv_len_dev.as_ref().unwrap();
        if write_kv_len {
            unsafe {
                cuda_core::memcpy_htod_async::<i32>(
                    kv_len_dev.device_pointer().cu_deviceptr(),
                    &kv_len_i as *const i32,
                    1,
                    &self.stream,
                )
            }
            .map_err(|e| {
                KernelError::InvalidConfig(format!("paged_attn_inputs kv_len H2D: {e}"))
            })?;
        }

        Ok((
            views,
            self.block_table_dev.as_ref().unwrap().clone(),
            kv_len_dev.clone(),
        ))
    }

    pub fn gpu_max_seq_len(&self) -> usize {
        self.gpu_max_seq_len
    }

    /// Token capacity of the (possibly pooled) GPU cache.
    pub fn gpu_capacity_tokens(&self) -> usize {
        self.gpu_max_seq_len
    }

    /// Monotonic generation counter, bumped on every capacity change
    /// (pooled growth).  Captured CUDA graphs compare it to detect
    /// in-place growth that pointer validation cannot see.
    pub fn capacity_gen(&self) -> usize {
        self.capacity_gen
    }

    // ========================================================================
    // Tiering: DRAM fallback (p20 phase 4 / the p24-kv-swap mechanism)
    // ========================================================================

    /// Upload the host mirror's live prefix (`seq_len` tokens) into the
    /// pool at `base_page` (dtype-aware H2D: f32 straight, f16/e4m3
    /// quantized on the host via the SHARED helpers, matching the append
    /// path's cast semantics).  Shared by `swap_in` (fresh run) and the
    /// serving prefix-cache reseed (existing run).  The mirror's f32
    /// values that came from a device sync are exactly the dequantized
    /// pool bits, so requantization is a no-op -- the uploaded run is
    /// bit-identical to the one the mirror was synced from.
    fn upload_mirror_into_run(&mut self, base_page: usize) -> Result<(), KernelError> {
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let live_elems = self.seq_len * self.kv_dim;
        let dtype = self.k_device.kv_dtype();
        // f16/e4m3 pools: the f32 mirror is quantized to the pool's bits
        // on the host via the SHARED helpers (matching the append path's
        // cast semantics -- e4m3 RNE + saturation + subnormal flush),
        // then uploaded.
        let mut f16_tmp: Vec<u16> = if dtype == KvDtype::F16 && live_elems > 0 {
            vec![0u16; live_elems]
        } else {
            Vec::new()
        };
        let mut e4m3_tmp: Vec<u8> = if dtype == KvDtype::E4M3 && live_elems > 0 {
            vec![0u8; live_elems]
        } else {
            Vec::new()
        };
        for layer in 0..self.n_layers {
            let elem = self.k_device.elem_size() as u64;
            let k_dst =
                self.k_device.ptr(layer) + (base_page * block_size * self.kv_dim) as u64 * elem;
            let v_dst =
                self.v_device.ptr(layer) + (base_page * block_size * self.kv_dim) as u64 * elem;
            if live_elems > 0 {
                if dtype == KvDtype::F16 {
                    for (dst, mirror) in [(k_dst, &self.k_host), (v_dst, &self.v_host)] {
                        crate::kv_cache::f32_slice_to_f16_bits(
                            &mirror[layer][..live_elems],
                            &mut f16_tmp,
                        );
                        unsafe {
                            cuda_core::sys::cuMemcpyHtoDAsync_v2(
                                dst,
                                f16_tmp.as_ptr() as *const _,
                                live_elems * elem as usize,
                                self.stream.cu_stream(),
                            );
                        }
                    }
                } else if dtype == KvDtype::E4M3 {
                    for (dst, mirror) in [(k_dst, &self.k_host), (v_dst, &self.v_host)] {
                        for (d, &s) in e4m3_tmp.iter_mut().zip(mirror[layer][..live_elems].iter()) {
                            *d = tempura_kernels::e4m3::f32_to_e4m3_bits(s);
                        }
                        unsafe {
                            cuda_core::sys::cuMemcpyHtoDAsync_v2(
                                dst,
                                e4m3_tmp.as_ptr() as *const _,
                                live_elems * elem as usize,
                                self.stream.cu_stream(),
                            );
                        }
                    }
                } else {
                    unsafe {
                        cuda_core::sys::cuMemcpyHtoDAsync_v2(
                            k_dst,
                            self.k_host[layer].as_ptr() as *const _,
                            live_elems * f32_bytes as usize,
                            self.stream.cu_stream(),
                        );
                        cuda_core::sys::cuMemcpyHtoDAsync_v2(
                            v_dst,
                            self.v_host[layer].as_ptr() as *const _,
                            live_elems * f32_bytes as usize,
                            self.stream.cu_stream(),
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Serving prefix-cache reseed: write a cached per-layer KV
    /// snapshot (`tokens` tokens, in this pool's own dtype -- raw f16/
    /// e4m3 bits decode to f32 values that the upload cast re-encodes
    /// to the SAME bits) into this run's host mirror and upload it,
    /// making the run's live prefix exactly the cached span (the state
    /// a full prefill of those tokens would have left behind).  Returns
    /// false -- run untouched, caller falls back to a full prefill --
    /// on any shape mismatch or capacity/upload failure.
    pub fn reseed_prefix(
        &mut self,
        k_data: &[std::sync::Arc<crate::kv_cache::KvSnapshot>],
        v_data: &[std::sync::Arc<crate::kv_cache::KvSnapshot>],
        tokens: usize,
    ) -> bool {
        if tokens == 0 || k_data.len() != self.n_layers || v_data.len() != self.n_layers {
            return false;
        }
        let elems = tokens * self.kv_dim;
        if k_data.iter().any(|k| k.len() < elems) || v_data.iter().any(|v| v.len() < elems) {
            return false;
        }
        if self.try_ensure_capacity(tokens).is_err() {
            return false;
        }
        let mut k_scratch = Vec::new();
        let mut v_scratch = Vec::new();
        for layer in 0..self.n_layers {
            self.append_host(
                layer,
                &k_data[layer].read_f32(&mut k_scratch)[..elems],
                &v_data[layer].read_f32(&mut v_scratch)[..elems],
                tokens,
            );
        }
        self.advance(tokens);
        if self.upload_host_prefix().is_err() {
            self.reset();
            return false;
        }
        true
    }

    /// Reseed THIS run from the host mirror (the serving prefix-cache
    /// reuse path): the caller has written the cached K/V into the
    /// mirror via `append_host` and advanced `seq_len`.  Uploads the
    /// live prefix at the CURRENT base page, drops the stale block
    /// table, and marks the mirror fresh.  The run's page capacity must
    /// already cover `seq_len` (`try_ensure_capacity`).
    pub fn upload_host_prefix(&mut self) -> Result<(), KernelError> {
        if self.pool.is_none() {
            return Ok(()); // dedicated caches have no run to reseed
        }
        let base = self.base_page;
        self.upload_mirror_into_run(base)?;
        self.block_table_dev = None;
        self.host_stale = false;
        Ok(())
    }

    /// Swap OUT to the DRAM tier: sync the host mirror (the DRAM copy)
    /// with the live prefix, then free the GPU run back to the pool.
    ///
    /// The sequence's KV now lives ONLY in the host mirror; another
    /// sequence can use the GPU pages.  Call [`Self::swap_in`] before any
    /// further GPU attention on this cache.  Attention cannot read a
    /// partially-swapped sequence (it needs the full prefix every step),
    /// so the granularity is the WHOLE RUN -- see the p24-kv-swap notes.
    pub fn swap_out(&mut self) -> Result<(), KernelError> {
        let Some(pool_arc) = self.pool.clone() else {
            // Dedicated caches have no pool to return pages to; the host
            // mirror is maintained by append_device already.
            return self.sync_host_from_device(self.seq_len);
        };
        // Sync first (stream-ordered D2H of the live prefix at the run
        // base), THEN free -- the pages must not be reused before the
        // copy completes, which stream ordering guarantees on this
        // cache's stream.
        self.sync_host_from_device(self.seq_len)?;
        self.swap_checksum = Some(self.mirror_bits_checksum());
        let freed_pages = self.run_pages;
        let cs = self.swap_checksum.unwrap();
        eprintln!(
            "[swap] out: seq={} base={} pages={} mirror_cs={cs:016x}",
            self.seq_len, self.base_page, freed_pages
        );
        let mut pool = pool_arc
            .lock()
            .map_err(|_| KernelError::InvalidConfig("pool mutex poisoned".into()))?;
        pool.free_pages_alloc(crate::gpu_page_pool::Run {
            start: self.base_page,
            pages: self.run_pages,
        });
        self.base_page = 0;
        self.run_pages = 0;
        self.gpu_max_seq_len = 0;
        self.capacity_gen += 1;
        self.block_table_dev = None;
        Ok(())
    }

    /// Swap IN from the DRAM tier: allocate a fresh run and upload the
    /// host mirror's live prefix into it.  The block table is rebuilt on
    /// the next paged attention call (contents = the NEW run's affine
    /// table); captured graphs re-capture via the capacity-gen check
    /// (the pointers changed).
    pub fn swap_in(&mut self, tokens: usize) -> Result<(), KernelError> {
        let Some(pool_arc) = self.pool.clone() else {
            return Ok(()); // dedicated: nothing to do (mirror is live)
        };
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        let want = tokens.max(self.seq_len);
        let need_pages = want.div_ceil(block_size);
        let mut pool = pool_arc
            .lock()
            .map_err(|_| KernelError::InvalidConfig("pool mutex poisoned".into()))?;
        let run = pool
            .alloc_pages_from_largest(need_pages)
            .ok_or_else(|| KernelError::InvalidConfig("KV pool exhausted on swap-in".into()))?;
        drop(pool);
        self.upload_mirror_into_run(run.start)?;
        self.base_page = run.start;
        self.run_pages = run.pages;
        self.gpu_max_seq_len = run.pages * block_size;
        self.capacity_gen += 1;
        self.block_table_dev = None;
        self.host_stale = false;
        // Verify the uploaded prefix bit-for-bit against the swap_out
        // checksum (p24 A/B debug: the swapped sessions diverged by one
        // token at resume -- this pins whether the KV data survived).
        if let Some(cs_out) = self.swap_checksum {
            let cs_dev = self.device_prefix_bits_checksum(run.start, self.seq_len);
            eprintln!(
                "[swap] in: seq={} base={} pages={} mirror_cs={cs_out:016x} device_cs={cs_dev:016x} {}",
                self.seq_len,
                run.start,
                run.pages,
                if cs_out == cs_dev { "EXACT" } else { "MISMATCH" }
            );
        }
        Ok(())
    }

    /// Sum of the raw f32 bits of the host mirror's live prefix (all
    /// layers, K and V) -- a bit-exact fingerprint for swap verification.
    fn mirror_bits_checksum(&self) -> u64 {
        let live = self.seq_len * self.kv_dim;
        let mut cs: u64 = 0;
        for layer in 0..self.n_layers {
            for v in &self.k_host[layer][..live] {
                cs = cs.wrapping_add(v.to_bits() as u64);
            }
            for v in &self.v_host[layer][..live] {
                cs = cs.wrapping_add(v.to_bits() as u64);
            }
        }
        cs
    }

    /// Same fingerprint, read back from the device run at `base_page`.
    /// f16/e4m3 pools: the raw bits are converted back to f32 BEFORE
    /// summing, so the value matches [`Self::mirror_bits_checksum`] (the
    /// mirror holds the dequantized values; the e4m3 conversion is the
    /// SHARED reader -- exact for normals, subnormals flush, same as the
    /// mirror sync).
    fn device_prefix_bits_checksum(&self, base_page: usize, tokens: usize) -> u64 {
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        let elem = self.k_device.elem_size();
        let live = tokens * self.kv_dim;
        let dtype = self.k_device.kv_dtype();
        let mut buf32 = vec![0.0f32; live];
        let mut buf16 = if dtype == KvDtype::F16 {
            vec![0u16; live]
        } else {
            Vec::new()
        };
        let mut buf8 = if dtype == KvDtype::E4M3 {
            vec![0u8; live]
        } else {
            Vec::new()
        };
        let mut cs: u64 = 0;
        let base_off = (base_page * block_size * self.kv_dim) as u64 * elem as u64;
        for layer in 0..self.n_layers {
            for is_k in [true, false] {
                let src = if is_k {
                    self.k_device.ptr(layer) + base_off
                } else {
                    self.v_device.ptr(layer) + base_off
                };
                if dtype == KvDtype::F16 {
                    let rc = unsafe {
                        cuda_core::sys::cuMemcpyDtoHAsync_v2(
                            buf16.as_mut_ptr() as *mut _,
                            src,
                            live * elem,
                            self.stream.cu_stream(),
                        )
                    };
                    if rc != 0 {
                        return u64::MAX;
                    }
                    self.stream.synchronize().ok();
                    for &h in &buf16 {
                        cs = cs.wrapping_add(half::f16::from_bits(h).to_f32().to_bits() as u64);
                    }
                    continue;
                }
                if dtype == KvDtype::E4M3 {
                    let rc = unsafe {
                        cuda_core::sys::cuMemcpyDtoHAsync_v2(
                            buf8.as_mut_ptr() as *mut _,
                            src,
                            live * elem,
                            self.stream.cu_stream(),
                        )
                    };
                    if rc != 0 {
                        return u64::MAX;
                    }
                    self.stream.synchronize().ok();
                    for &b in &buf8 {
                        cs = cs.wrapping_add(
                            tempura_kernels::e4m3::e4m3_bits_to_f32(b).to_bits() as u64
                        );
                    }
                    continue;
                }
                let rc = unsafe {
                    cuda_core::sys::cuMemcpyDtoHAsync_v2(
                        buf32.as_mut_ptr() as *mut _,
                        src,
                        live * elem,
                        self.stream.cu_stream(),
                    )
                };
                if rc != 0 {
                    return u64::MAX; // unreadable -- report as mismatch
                }
                self.stream.synchronize().ok();
                for v in &buf32 {
                    cs = cs.wrapping_add(v.to_bits() as u64);
                }
            }
        }
        cs
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// Upload the live K/V prefix (first `kv_len` tokens) for `layer` to
    /// device and return the resulting device tensors.
    ///
    /// The returned tensors are flat 1-D tensors of length `kv_len * kv_dim`
    /// on the GPU -- ready to pass to `CutileFlashAttention::forward_device`.
    #[allow(clippy::type_complexity)]
    pub fn get_kv_device(
        &self,
        layer: usize,
        kv_len: usize,
    ) -> Result<(Arc<Tensor<f32>>, Arc<Tensor<f32>>), KernelError> {
        let stride = self.kv_dim;
        let len = kv_len * stride;

        let k_slice = Arc::new(self.k_host[layer][..len].to_vec());
        let v_slice = Arc::new(self.v_host[layer][..len].to_vec());

        let k_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&k_slice)
            .sync_on(&self.stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let v_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&v_slice)
            .sync_on(&self.stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        Ok((k_dev, v_dev))
    }
}

impl Drop for CutileKvCache {
    /// Free the run back to the pool (pooled mode).  Without this, a
    /// completed session's pages are lost forever when the pool outlives
    /// the session (the server's process-lifetime pool) -- dropping the
    /// cache only released the pool Arc.  `swap_out` zeroes `run_pages`,
    /// so a swapped-out cache drops without double-freeing.
    ///
    /// Stream ordering makes the free safe against in-flight kernels:
    /// every kernel touching this run was launched on the pool's stream,
    /// and any future writer of these pages is allocated and launched
    /// behind the free on the same stream (the swap_out argument).
    fn drop(&mut self) {
        if self.run_pages == 0 {
            return;
        }
        if let Some(pool_arc) = self.pool.clone() {
            if let Ok(mut pool) = pool_arc.lock() {
                pool.free_pages_alloc(crate::gpu_page_pool::Run {
                    start: self.base_page,
                    pages: self.run_pages,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::gpu_page_pool::Run;

    fn make_stream() -> Arc<Stream> {
        use cuda_core::Device;
        let dev = Device::new(0).expect("no CUDA device");
        let ctx = dev.primary_context().expect("primary context failed");
        ctx.new_stream().expect("stream creation failed")
    }

    #[test]
    fn test_spec_row_views_share_run_and_drop_clean() {
        // Spec-verify views: per-row seq_lens, shared run identity, and
        // Drop is a no-op (run_pages == 0) so the owner keeps its pages.
        let config = ModelConfig::tiny_test();
        let stream = make_stream();
        let kv_dim = config.num_kv_heads * config.head_dim;
        // new_pooled rounds `initial_tokens` up with growth headroom
        // (+16 pages min) -- the pool must hold that or allocation
        // fails with "KV pool exhausted" (the pool itself is fine).
        let total_pages =
            CutileKvCache::pages_for_tokens(4) + CutileKvCache::GROWTH_HEADROOM_PAGES + 8;
        let pool =
            GpuKvPagePool::new_with_dims(config.num_layers, kv_dim, total_pages, stream.clone())
                .unwrap();
        let pool = Arc::new(std::sync::Mutex::new(pool));
        let mut cache = CutileKvCache::new_pooled(&config, pool.clone(), 4, stream).unwrap();
        cache.advance(3);
        let free_before = pool.lock().unwrap().free_pages();
        let views = cache.spec_row_views(&[3, 4, 5]);
        assert_eq!(
            views.iter().map(|v| v.seq_len()).collect::<Vec<_>>(),
            vec![3, 4, 5]
        );
        assert!(views.iter().all(|v| v.base_page() == cache.base_page()));
        assert!(views.iter().all(|v| v.kv_dtype() == cache.kv_dtype()));
        assert!(views.iter().all(|v| v.run_pages() == 0));
        drop(views);
        // Views must not have returned the owner's pages to the pool.
        assert_eq!(pool.lock().unwrap().free_pages(), free_before);
        drop(cache);
        assert!(pool.lock().unwrap().free_pages() > free_before);
    }

    /// The compaction relocation is a pure MOVE of the live prefix:
    /// device bits are IDENTICAL before/after, pool page count is
    /// conserved, and the coalescing promise (a contiguous
    /// `need`-page run where none existed) is delivered.  The
    /// geometry is the deferral signature: 48 free pages total, no
    /// contiguous 32 (the 2026-12-08d "need 320, 368 free" shape).
    #[test]
    fn test_relocate_to_compaction_bit_identity() {
        let config = ModelConfig::tiny_test();
        let stream = make_stream();
        let kv_dim = config.num_kv_heads * config.head_dim;
        let pool =
            GpuKvPagePool::new_with_dims(config.num_layers, kv_dim, 256, stream.clone()).unwrap();
        let pool = Arc::new(std::sync::Mutex::new(pool));
        let mut cache = CutileKvCache::new_pooled(&config, pool.clone(), 64, stream).unwrap();
        // The initial run: pages_for(64)=4 pages + 16 margin = 20 at
        // the largest (whole free) pool -> base 0.
        assert_eq!(cache.base_page(), 0);
        assert_eq!(cache.run_pages(), 20);

        // Patterned live prefix (48 tokens) in the host mirror, then
        // uploaded into the run (the swap_in upload path).
        let live = 48;
        for layer in 0..config.num_layers {
            for i in 0..live * kv_dim {
                cache.k_host[layer][i] = (i as f32) * 0.25 + layer as f32;
                cache.v_host[layer][i] = -(i as f32) * 0.125 - layer as f32;
            }
        }
        cache.advance(live);
        cache.upload_mirror_into_run(0).unwrap();
        let cs_before = cache.device_prefix_bits_checksum(0, live);
        assert_ne!(cs_before, 0, "the pattern must be non-trivial");
        assert_ne!(cs_before, u64::MAX);

        // Fragmentation: keeper runs + free slivers so the pool has 48
        // free pages but no contiguous 32.
        {
            let mut p = pool.lock().unwrap();
            let k1 = p.alloc_pages_exact(36, 20).unwrap(); // keeper [36,56)
                                                           // (the carve leaves the [20,36) sliver free naturally)
            let r2 = p.alloc_pages_exact(56, 20).unwrap(); // (will be freed: hole)
            let k2 = p.alloc_pages_exact(76, 168).unwrap(); // keeper [76,244)
            p.free_pages_alloc(r2); // free the [56,76) hole -> 16+20+12 free
                                    // k1/k2 stay allocated (the other sessions' runs).
            assert!(k1.pages == 20 && k2.pages == 168);
            let free = p.free_pages();
            let largest = p.largest_free_run();
            assert_eq!(free, 48, "16 + 20 + 12 slivers");
            assert_eq!(largest, 20, "no contiguous 32 -- the deferral signature");
        }

        // Plan: the only live cache's run must move into the [56,76)
        // hole so its vacated [0,20) coalesces with the [20,36) sliver
        // into a 36-page run.
        let victim = Run {
            start: cache.base_page(),
            pages: cache.run_pages(),
        };
        let (v, target) = {
            let p = pool.lock().unwrap();
            p.plan_compaction(&[victim], 32).expect("plan exists")
        };
        assert_eq!(v, victim);
        assert_eq!(
            target,
            Run {
                start: 56,
                pages: 20
            }
        );
        // Execute exactly as the engine does.
        let reserved = pool
            .lock()
            .unwrap()
            .alloc_pages_exact(target.start, target.pages)
            .expect("planned target allocates");
        cache.relocate_to(reserved).unwrap();

        // Bit identity of the moved prefix.
        let cs_after = cache.device_prefix_bits_checksum(cache.base_page(), live);
        assert_eq!(cs_after, cs_before, "relocation must not corrupt KV");
        // Placement + conservation.
        assert_eq!(cache.base_page(), 56);
        assert_eq!(cache.run_pages(), 20);
        assert_eq!(pool.lock().unwrap().free_pages(), 48);
        assert!(pool.lock().unwrap().largest_free_run() >= 32);
        // A 32-page allocation now succeeds (the unblocking promise).
        let grown = pool.lock().unwrap().alloc_pages_from_largest(32);
        assert!(grown.is_some());
        pool.lock().unwrap().free_pages_alloc(grown.unwrap());
    }

    /// COMPACTION COST PROBE (run explicitly: `cargo test -- --ignored
    /// relocate_cost_probe --nocapture`).  Times the real compaction
    /// relocation (enqueue + device copy, synchronized) at Llama-8B
    /// serving geometry (f16 pool, 32 layers, kv_dim 1024 = 128
    /// KiB/token) across victim sizes -- the µs/MB numbers that feed
    /// the trigger policy's cost accounting (docs/status 2026-12-10).
    #[test]
    #[ignore]
    fn relocate_cost_probe() {
        let stream = make_stream();
        let (n_layers, kv_dim) = (32usize, 1024usize);
        for tokens in [512usize, 2048, 8192] {
            let mut config = ModelConfig::tiny_test();
            config.num_layers = n_layers;
            config.num_kv_heads = 8;
            config.head_dim = 128;
            config.max_seq_len = 8192;
            let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
            // The victim run new_pooled carves: tokens rounded to pages
            // + the +16-page growth margin.
            let v_pages = tokens.div_ceil(block_size) + CutileKvCache::GROWTH_HEADROOM_PAGES;
            // Universe: victim run + a 16-page keeper + an equal hole.
            let total = 2 * v_pages + 16;
            let pool = GpuKvPagePool::new_with_dims_dtype(
                n_layers,
                kv_dim,
                total,
                stream.clone(),
                KvDtype::F16,
            )
            .unwrap();
            let pool = Arc::new(std::sync::Mutex::new(pool));
            let mut cache =
                CutileKvCache::new_pooled(&config, pool.clone(), tokens, stream.clone())
                    .expect("victim run");
            assert_eq!(cache.run_pages(), v_pages);
            // Fill the live prefix and upload (the bytes actually moved).
            for layer in 0..n_layers {
                for i in 0..tokens * kv_dim {
                    cache.k_host[layer][i] = i as f32 * 0.25 + layer as f32;
                    cache.v_host[layer][i] = -(i as f32) * 0.125 - layer as f32;
                }
            }
            cache.advance(tokens);
            cache.upload_mirror_into_run(cache.base_page()).unwrap();
            // The hole the plan would pick: reserve the exact target.
            let target = pool
                .lock()
                .unwrap()
                .alloc_pages_exact(v_pages + 16, v_pages)
                .expect("hole");
            let bytes = cache.live_copy_bytes();
            let t0 = std::time::Instant::now();
            cache.relocate_to(target).unwrap();
            let _ = cache.snapshot_stream().synchronize();
            let us = t0.elapsed().as_micros() as u64;
            println!(
                "[cost-probe] victim {tokens} tokens ({v_pages} pages): {bytes} bytes \
                 in {us} µs = {:.2} GB/s",
                bytes as f64 / (us.max(1) as f64 * 1e-6)
            );
            let cs = cache.device_prefix_bits_checksum(cache.base_page(), tokens);
            assert_ne!(cs, 0);
        }
    }

    #[test]
    fn test_gpu_kv_cache_append_and_advance() {
        let config = ModelConfig::tiny_test();
        let stream = make_stream();
        let mut cache = CutileKvCache::new(&config, stream).unwrap();

        assert_eq!(cache.seq_len(), 0);

        let kv_dim = config.num_kv_heads * config.head_dim;
        let k: Vec<f32> = (0..kv_dim).map(|i| i as f32 * 0.1).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| i as f32 * 0.2).collect();

        cache.append_host(0, &k, &v, 1);
        cache.advance(1);

        assert_eq!(cache.seq_len(), 1);
        // Host mirror should contain the appended data at offset 0.
        assert!((cache.k_host[0][0] - k[0]).abs() < 1e-6);
    }

    #[test]
    fn test_gpu_kv_cache_get_kv_device_roundtrip() {
        let config = ModelConfig::tiny_test();
        let stream = make_stream();
        let mut cache = CutileKvCache::new(&config, Arc::clone(&stream)).unwrap();

        let kv_dim = config.num_kv_heads * config.head_dim;
        let k: Vec<f32> = (0..kv_dim).map(|i| (i + 1) as f32).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| (i + 1) as f32 * 2.0).collect();

        cache.append_host(0, &k, &v, 1);
        cache.advance(1);

        let (k_dev, v_dev) = cache.get_kv_device(0, 1).unwrap();

        let k_back: Vec<f32> = k_dev.to_host_vec().sync_on(&stream).unwrap();
        let v_back: Vec<f32> = v_dev.to_host_vec().sync_on(&stream).unwrap();

        assert_eq!(k_back.len(), kv_dim);
        for i in 0..kv_dim {
            assert!((k_back[i] - k[i]).abs() < 1e-5, "k mismatch at {i}");
            assert!((v_back[i] - v[i]).abs() < 1e-5, "v mismatch at {i}");
        }
    }

    #[test]
    fn test_gpu_kv_cache_reset() {
        let config = ModelConfig::tiny_test();
        let stream = make_stream();
        let mut cache = CutileKvCache::new(&config, stream).unwrap();

        let kv_dim = config.num_kv_heads * config.head_dim;
        let k: Vec<f32> = vec![1.0; kv_dim];
        let v: Vec<f32> = vec![2.0; kv_dim];
        cache.append_host(0, &k, &v, 1);
        cache.advance(1);
        assert_eq!(cache.seq_len(), 1);

        cache.reset();
        assert_eq!(cache.seq_len(), 0);
    }

    /// The async prefix-store machinery's correctness gate, per pool
    /// dtype: (a) the ENQUEUED raw-bits snapshot equals what the
    /// blocking sync_host_from_device path produces (converted back
    /// through the same helpers); (b) a reseed from the raw snapshot
    /// reproduces the original cache's mirror BIT-EXACTLY (raw bits ->
    /// f32 -> the upload cast's re-encode is the identity for f16/e4m3,
    /// trivially so for f32).
    #[test]
    fn test_prefix_snapshot_raw_bits_and_reseed_roundtrip() {
        for dtype in [KvDtype::F32, KvDtype::F16, KvDtype::E4M3] {
            let config = ModelConfig::tiny_test();
            let stream = make_stream();
            let kv_dim = config.num_kv_heads * config.head_dim;
            let n_layers = config.num_layers;
            let tokens = 13;
            let total_pages =
                CutileKvCache::pages_for_tokens(tokens) + CutileKvCache::GROWTH_HEADROOM_PAGES + 8;
            let pool = GpuKvPagePool::new_with_dims_dtype(
                n_layers,
                kv_dim,
                total_pages,
                stream.clone(),
                dtype,
            )
            .unwrap();
            let pool = std::sync::Arc::new(std::sync::Mutex::new(pool));
            let mut cache =
                CutileKvCache::new_pooled(&config, pool.clone(), tokens, stream.clone()).unwrap();
            let elems = tokens * kv_dim;
            let src: Vec<f32> = (0..elems * n_layers)
                .map(|i| ((i * 37) % 211) as f32 * if i % 2 == 0 { 0.01 } else { -0.03 })
                .collect();
            for l in 0..n_layers {
                let s = l * elems;
                cache.append_host(l, &src[s..s + elems], &src[s..s + elems], tokens);
            }
            cache.advance(tokens);
            cache.upload_host_prefix().unwrap();

            // The quantized reference: the pool holds RNE(f16/src) (or
            // the e4m3 encode) of the mirror's f32 -- the mirror itself
            // stays the UNquantized host source right after the upload
            // (host_stale == false, so sync_host_from_device would
            // early-return).  Bits-level truth for a pool-dtype cache:
            // quant(src) bits -> f32.
            let expected_q: Vec<f32> = match dtype {
                KvDtype::F32 => src.clone(),
                KvDtype::F16 => {
                    let mut bits = vec![0u16; src.len()];
                    crate::kv_cache::f32_slice_to_f16_bits(&src, &mut bits);
                    let mut out = vec![0.0f32; src.len()];
                    crate::kv_cache::f16_bits_to_f32_slice(&bits, &mut out);
                    out
                }
                KvDtype::E4M3 => src
                    .iter()
                    .map(|&x| {
                        tempura_kernels::e4m3::e4m3_bits_to_f32(
                            tempura_kernels::e4m3::f32_to_e4m3_bits(x),
                        )
                    })
                    .collect(),
            };

            // (a) raw enqueued snapshot == the sync path's mirror.
            // Device-staged exactly like the server snapshotter: D2D
            // into a staging buffer on this cache's stream, then a
            // blocking D2H from the stable copy.
            let elem = match dtype {
                KvDtype::F32 => 4,
                KvDtype::F16 => 2,
                KvDtype::E4M3 => 1,
            };
            let tensor_bytes = elems * elem;
            let total_bytes = tensor_bytes * 2 * n_layers;
            let mut stage = 0u64;
            unsafe {
                assert_eq!(
                    cuda_core::sys::cuMemAllocAsync(
                        &mut stage as *mut cuda_core::sys::CUdeviceptr,
                        total_bytes,
                        stream.cu_stream()
                    ),
                    0
                );
            }
            let tb = cache
                .enqueue_prefix_snapshot(tokens, stage, total_bytes)
                .unwrap();
            assert_eq!(tb, tensor_bytes);
            let event = stream.context().new_event().unwrap();
            event.record(&stream).unwrap();
            event.synchronize().unwrap();
            let mut dst = vec![0u8; total_bytes];
            unsafe {
                assert_eq!(
                    cuda_core::sys::cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut _, stage, total_bytes),
                    0
                );
            }

            cache.sync_host_from_device(tokens).unwrap();
            let mut conv = Vec::new();
            for t in 0..2 * n_layers {
                let l = t / 2; // t even = K, odd = V (both hold the same source)
                let raw = &dst[t * tensor_bytes..(t + 1) * tensor_bytes];
                let off = l * elems;
                let want = &expected_q[off..off + elems];
                let snap = match dtype {
                    KvDtype::F32 => {
                        let v: Vec<f32> = unsafe {
                            std::slice::from_raw_parts(raw.as_ptr() as *const f32, elems).to_vec()
                        };
                        crate::kv_cache::KvSnapshot::F32(v)
                    }
                    KvDtype::F16 => {
                        let v: Vec<u16> = unsafe {
                            std::slice::from_raw_parts(raw.as_ptr() as *const u16, elems).to_vec()
                        };
                        crate::kv_cache::KvSnapshot::F16(v)
                    }
                    KvDtype::E4M3 => crate::kv_cache::KvSnapshot::E4m3(raw[..elems].to_vec()),
                };
                let got = snap.read_f32(&mut conv);
                assert_eq!(got, want, "dtype={dtype:?} tensor {t} bits diverge");
            }

            // (b) reseed a FRESH run from the raw snapshots: the
            // reseeded cache's device-resident KV must reproduce the
            // original's mirror bit-for-bit.
            let mut k_data = Vec::with_capacity(n_layers);
            let mut v_data = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let kt = &dst[(2 * l) * tensor_bytes..(2 * l + 1) * tensor_bytes];
                let vt = &dst[(2 * l + 1) * tensor_bytes..(2 * l + 2) * tensor_bytes];
                k_data.push(std::sync::Arc::new(match dtype {
                    KvDtype::F32 => crate::kv_cache::KvSnapshot::F32(unsafe {
                        std::slice::from_raw_parts(kt.as_ptr() as *const f32, elems).to_vec()
                    }),
                    KvDtype::F16 => crate::kv_cache::KvSnapshot::F16(unsafe {
                        std::slice::from_raw_parts(kt.as_ptr() as *const u16, elems).to_vec()
                    }),
                    KvDtype::E4M3 => crate::kv_cache::KvSnapshot::E4m3(kt[..elems].to_vec()),
                }));
                v_data.push(std::sync::Arc::new(match dtype {
                    KvDtype::F32 => crate::kv_cache::KvSnapshot::F32(unsafe {
                        std::slice::from_raw_parts(vt.as_ptr() as *const f32, elems).to_vec()
                    }),
                    KvDtype::F16 => crate::kv_cache::KvSnapshot::F16(unsafe {
                        std::slice::from_raw_parts(vt.as_ptr() as *const u16, elems).to_vec()
                    }),
                    KvDtype::E4M3 => crate::kv_cache::KvSnapshot::E4m3(vt[..elems].to_vec()),
                }));
            }
            let pool2 = GpuKvPagePool::new_with_dims_dtype(
                n_layers,
                kv_dim,
                total_pages,
                stream.clone(),
                dtype,
            )
            .unwrap();
            let mut reseeded = CutileKvCache::new_pooled(
                &config,
                std::sync::Arc::new(std::sync::Mutex::new(pool2)),
                tokens,
                stream.clone(),
            )
            .unwrap();
            assert!(reseeded.reseed_prefix(&k_data, &v_data, tokens));
            // Force a REAL device readback on both caches (the mirrors
            // are "fresh" after the uploads).
            reseeded.mark_host_stale();
            reseeded.sync_host_from_device(tokens).unwrap();
            cache.mark_host_stale();
            cache.sync_host_from_device(tokens).unwrap();
            for l in 0..n_layers {
                let off = l * elems;
                let want = &expected_q[off..off + elems];
                assert_eq!(
                    &reseeded.k_host[l][..elems],
                    want,
                    "dtype={dtype:?} layer {l} K reseed not bit-exact"
                );
                assert_eq!(&reseeded.v_host[l][..elems], want);
                // The ORIGINAL cache's device truth must agree with the
                // reseeded one -- the round-trip claim, end to end.
                assert_eq!(&reseeded.k_host[l][..elems], &cache.k_host[l][..elems]);
                assert_eq!(&reseeded.v_host[l][..elems], &cache.v_host[l][..elems]);
            }
            unsafe {
                cuda_core::sys::cuMemFreeAsync(stage, std::ptr::null_mut());
            }
        }
    }

    /// The block-granular store's range snapshot (#25):
    /// `enqueue_prefix_snapshot_range(start, n)` must produce exactly
    /// the mirror's bits at positions [start..start+n) -- an offset
    /// mistake would silently store WRONG KV and the reseed would
    /// diverge warm-vs-cold only on real models.
    #[test]
    fn test_prefix_snapshot_range_raw_bits() {
        for dtype in [KvDtype::F32, KvDtype::F16, KvDtype::E4M3] {
            let config = ModelConfig::tiny_test();
            let stream = make_stream();
            let kv_dim = config.num_kv_heads * config.head_dim;
            let n_layers = config.num_layers;
            let tokens = 40;
            let total_pages =
                CutileKvCache::pages_for_tokens(tokens) + CutileKvCache::GROWTH_HEADROOM_PAGES + 8;
            let pool = GpuKvPagePool::new_with_dims_dtype(
                n_layers,
                kv_dim,
                total_pages,
                stream.clone(),
                dtype,
            )
            .unwrap();
            let pool = std::sync::Arc::new(std::sync::Mutex::new(pool));
            let mut cache =
                CutileKvCache::new_pooled(&config, pool, tokens, stream.clone()).unwrap();
            let elems = tokens * kv_dim;
            let src: Vec<f32> = (0..elems * n_layers)
                .map(|i| ((i * 37) % 211) as f32 * if i % 2 == 0 { 0.01 } else { -0.03 })
                .collect();
            for l in 0..n_layers {
                let s = l * elems;
                cache.append_host(l, &src[s..s + elems], &src[s..s + elems], tokens);
            }
            cache.advance(tokens);
            cache.upload_host_prefix().unwrap();
            cache.mark_host_stale();
            cache.sync_host_from_device(tokens).unwrap();

            let expected_q: Vec<f32> = match dtype {
                KvDtype::F32 => src.clone(),
                KvDtype::F16 => {
                    let mut bits = vec![0u16; src.len()];
                    crate::kv_cache::f32_slice_to_f16_bits(&src, &mut bits);
                    let mut out = vec![0.0f32; src.len()];
                    crate::kv_cache::f16_bits_to_f32_slice(&bits, &mut out);
                    out
                }
                KvDtype::E4M3 => src
                    .iter()
                    .map(|&x| {
                        tempura_kernels::e4m3::e4m3_bits_to_f32(
                            tempura_kernels::e4m3::f32_to_e4m3_bits(x),
                        )
                    })
                    .collect(),
            };

            let elem = match dtype {
                KvDtype::F32 => 4,
                KvDtype::F16 => 2,
                KvDtype::E4M3 => 1,
            };
            let start = 24; // block-shaped span, not from 0
            let span = tokens - start;
            let span_elems = span * kv_dim;
            let tensor_bytes = span_elems * elem;
            let total_bytes = tensor_bytes * 2 * n_layers;
            let mut stage = 0u64;
            unsafe {
                assert_eq!(
                    cuda_core::sys::cuMemAllocAsync(
                        &mut stage as *mut cuda_core::sys::CUdeviceptr,
                        total_bytes,
                        stream.cu_stream()
                    ),
                    0
                );
            }
            let tb = cache
                .enqueue_prefix_snapshot_range(start, span, stage, total_bytes)
                .unwrap();
            assert_eq!(tb, tensor_bytes);
            let event = stream.context().new_event().unwrap();
            event.record(&stream).unwrap();
            event.synchronize().unwrap();
            let mut dst = vec![0u8; total_bytes];
            unsafe {
                assert_eq!(
                    cuda_core::sys::cuMemcpyDtoHAsync_v2(
                        dst.as_mut_ptr() as *mut _,
                        stage,
                        total_bytes,
                        stream.cu_stream()
                    ),
                    0
                );
            }
            stream.synchronize().unwrap();

            let mut conv = Vec::new();
            for t in 0..2 * n_layers {
                let l = t / 2;
                let raw = &dst[t * tensor_bytes..(t + 1) * tensor_bytes];
                let want_off = l * elems + start * kv_dim;
                let want = &expected_q[want_off..want_off + span_elems];
                let snap = match dtype {
                    KvDtype::F32 => {
                        let v: Vec<f32> = unsafe {
                            std::slice::from_raw_parts(raw.as_ptr() as *const f32, span_elems)
                                .to_vec()
                        };
                        crate::kv_cache::KvSnapshot::F32(v)
                    }
                    KvDtype::F16 => {
                        let v: Vec<u16> = unsafe {
                            std::slice::from_raw_parts(raw.as_ptr() as *const u16, span_elems)
                                .to_vec()
                        };
                        crate::kv_cache::KvSnapshot::F16(v)
                    }
                    KvDtype::E4M3 => crate::kv_cache::KvSnapshot::E4m3(raw[..span_elems].to_vec()),
                };
                let got = snap.read_f32(&mut conv);
                assert_eq!(got, want, "dtype={dtype:?} tensor {t} range bits diverge");
            }

            // Range validation fails closed: past-the-run and
            // overflowed starts must refuse, never snapshot garbage.
            assert!(cache
                .enqueue_prefix_snapshot_range(start, span + 1, stage, total_bytes)
                .is_err());
            assert!(cache
                .enqueue_prefix_snapshot_range(tokens + 1, 1, stage, total_bytes)
                .is_err());

            unsafe {
                cuda_core::sys::cuMemFreeAsync(stage, std::ptr::null_mut());
            }
        }
    }

    #[test]
    fn test_gpu_kv_cache_append_device_roundtrip() {
        use cutile::prelude::ToHostVec;

        let config = ModelConfig::tiny_test();
        let stream = make_stream();
        let mut cache = CutileKvCache::new(&config, Arc::clone(&stream)).unwrap();

        let kv_dim = config.num_kv_heads * config.head_dim;
        let k_vals: Vec<f32> = (0..kv_dim).map(|i| (i + 1) as f32).collect();
        let v_vals: Vec<f32> = (0..kv_dim).map(|i| (i + 1) as f32 * 2.0).collect();

        let k_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(k_vals.clone()))
            .sync_on(&stream)
            .unwrap()
            .into();
        let v_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(v_vals.clone()))
            .sync_on(&stream)
            .unwrap()
            .into();

        cache.append_device(0, &k_dev, &v_dev, 1).unwrap();
        cache.advance(1);

        // Verify host mirror.
        for i in 0..kv_dim {
            assert!(
                (cache.k_host[0][i] - k_vals[i]).abs() < 1e-5,
                "host k mismatch at {i}"
            );
            assert!(
                (cache.v_host[0][i] - v_vals[i]).abs() < 1e-5,
                "host v mismatch at {i}"
            );
        }

        // Verify GPU flat tensor (sync stream first to ensure D->D completed).
        unsafe {
            stream.synchronize().unwrap();
        }
        let k_gpu: Vec<f32> = cache
            .k_device(0)
            .expect("k_device")
            .to_host_vec()
            .sync_on(&stream)
            .unwrap();
        let v_gpu: Vec<f32> = cache
            .v_device(0)
            .expect("v_device")
            .to_host_vec()
            .sync_on(&stream)
            .unwrap();
        for i in 0..kv_dim {
            assert!(
                (k_gpu[i] - k_vals[i]).abs() < 1e-5,
                "GPU k mismatch at {i}: expected={} got={}",
                k_vals[i],
                k_gpu[i]
            );
            assert!(
                (v_gpu[i] - v_vals[i]).abs() < 1e-5,
                "GPU v mismatch at {i}: expected={} got={}",
                v_vals[i],
                v_gpu[i]
            );
        }
    }
}

// ============================================================================
// Shared GPU KV page pool (p20 step 4b)
// ============================================================================

/// A shared GPU KV pool with page-run allocation.
///
/// Sequences hold CONTIGUOUS runs of `block_size`-token pages allocated
/// from this pool ([`PageRunAllocator`], Kani-verified in
/// gpu_page_pool.rs), so a sequence's block table is affine
/// (`base_page + i`) and every contiguity-assuming reader works from a
/// base-shifted pointer -- no kernel/PTX changes.  This is the
/// foundation for sharing one pool across batch sequences (each batch
/// sequence today costs a FULL max-size buffer -- 1024MiB/seq at 4096
/// ctx; a run costs only the pages it uses) and for prefix
/// sharing/eviction later.
///
/// NOT yet wired into `CutileKvCache`/the decode graphs (that migration
/// touches graph-captured base pointers -- recorded as the p20 step-4b
/// follow-up); validated directly by the "GPU page pool" section of
/// bench-decode-ops.
pub struct GpuKvPagePool {
    /// Per-layer flat pools `[total_pages * page_stride]`, interleaved
    /// `[page, token_in_page, kv_head, head_dim]`.  Exactly one of the
    /// f32/f16 vecs is non-empty (the p24 f16 serving pool halves KV
    /// density; the wrapper's own session cache stays f32).
    k_pools: Vec<Arc<Tensor<f32>>>,
    v_pools: Vec<Arc<Tensor<f32>>>,
    k_pools_f16: Vec<Arc<Tensor<half::f16>>>,
    v_pools_f16: Vec<Arc<Tensor<half::f16>>>,
    /// e4m3 pools: raw u8 e4m3 bits (TEMPURA_KV_DTYPE=e4m3).
    k_pools_e4m3: Vec<Arc<Tensor<u8>>>,
    v_pools_e4m3: Vec<Arc<Tensor<u8>>>,
    alloc: crate::gpu_page_pool::PageRunAllocator,
    /// Elements per page (block_size * kv_dim).
    page_stride: usize,
    block_size: usize,
    kv_dim: usize,
    stream: Arc<Stream>,
}

unsafe impl Send for GpuKvPagePool {}
unsafe impl Sync for GpuKvPagePool {}

/// A contiguous page run allocated from a [`GpuKvPagePool`].
///
/// Holds everything the paged attention kernel needs: whole-pool rank-2
/// views, the run's affine block table (`base_page + i`, rank-2 `[pages,
/// 1]` -- rank-1 gather views do not JIT), and a kv_len device scalar
/// (execution-time read, CUDA-graph safe).  Freeing returns the pages to
/// the pool via [`GpuKvPagePool::free_run`].
pub struct GpuKvRun {
    base_page: usize,
    pages: usize,
    /// Per-layer rank-2 `[-1, head_dim]` views of the WHOLE pool (rows =
    /// token * n_kv_heads + kv_head; zero-copy `Reshape` views).
    k_views: Vec<Arc<Tensor<f32>>>,
    v_views: Vec<Arc<Tensor<f32>>>,
    block_table_dev: Arc<Tensor<i32>>,
    kv_len_dev: Arc<Tensor<i32>>,
    kv_dim: usize,
    block_size: usize,
    stream: Arc<Stream>,
}

unsafe impl Send for GpuKvRun {}
unsafe impl Sync for GpuKvRun {}

impl GpuKvPagePool {
    /// Allocate a pool of `total_pages` pages of `PAGED_BLOCK_SIZE`
    /// (16) tokens each, for `config`'s layer/kv geometry.
    pub fn new(
        config: &ModelConfig,
        total_pages: usize,
        stream: Arc<Stream>,
    ) -> Result<Self, KernelError> {
        Self::new_with_dims(
            config.num_layers,
            config.num_kv_heads * config.head_dim,
            total_pages,
            stream,
        )
    }

    /// Dimension-explicit constructor (tests / non-ModelConfig callers).
    pub fn new_with_dims(
        n_layers: usize,
        kv_dim: usize,
        total_pages: usize,
        stream: Arc<Stream>,
    ) -> Result<Self, KernelError> {
        Self::new_with_dims_dtype(n_layers, kv_dim, total_pages, stream, KvDtype::F32)
    }

    /// [`Self::new_with_dims`] with an explicit dtype: F16 halves and
    /// E4M3 quarters the pool bytes (the p24 f16 serving pool + its e4m3
    /// follow-on; the wrapper's own session cache stays f32).
    pub fn new_with_dims_dtype(
        n_layers: usize,
        kv_dim: usize,
        total_pages: usize,
        stream: Arc<Stream>,
        dtype: KvDtype,
    ) -> Result<Self, KernelError> {
        let block_size = tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE;
        let page_stride = block_size * kv_dim;
        let layer_elems = total_pages * page_stride;
        let mut k_pools = Vec::new();
        let mut v_pools = Vec::new();
        let mut k_pools_f16 = Vec::new();
        let mut v_pools_f16 = Vec::new();
        let mut k_pools_e4m3 = Vec::new();
        let mut v_pools_e4m3 = Vec::new();
        for _ in 0..n_layers {
            match dtype {
                KvDtype::F16 => {
                    let k: Arc<Tensor<half::f16>> = api::zeros::<half::f16>(&[layer_elems])
                        .sync_on(&stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                        .into();
                    let v: Arc<Tensor<half::f16>> = api::zeros::<half::f16>(&[layer_elems])
                        .sync_on(&stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                        .into();
                    k_pools_f16.push(k);
                    v_pools_f16.push(v);
                }
                KvDtype::E4M3 => {
                    let k: Arc<Tensor<u8>> = api::zeros::<u8>(&[layer_elems])
                        .sync_on(&stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                        .into();
                    let v: Arc<Tensor<u8>> = api::zeros::<u8>(&[layer_elems])
                        .sync_on(&stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                        .into();
                    k_pools_e4m3.push(k);
                    v_pools_e4m3.push(v);
                }
                KvDtype::F32 => {
                    let k: Arc<Tensor<f32>> = api::zeros::<f32>(&[layer_elems])
                        .sync_on(&stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                        .into();
                    let v: Arc<Tensor<f32>> = api::zeros::<f32>(&[layer_elems])
                        .sync_on(&stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                        .into();
                    k_pools.push(k);
                    v_pools.push(v);
                }
            }
        }
        Ok(Self {
            k_pools,
            v_pools,
            k_pools_f16,
            v_pools_f16,
            k_pools_e4m3,
            v_pools_e4m3,
            alloc: crate::gpu_page_pool::PageRunAllocator::new(total_pages),
            page_stride,
            block_size,
            kv_dim,
            stream,
        })
    }

    /// This pool's storage dtype.
    pub fn dtype(&self) -> KvDtype {
        if !self.k_pools.is_empty() {
            KvDtype::F32
        } else if !self.k_pools_f16.is_empty() {
            KvDtype::F16
        } else {
            KvDtype::E4M3
        }
    }

    /// Whether this pool stores f16 KV.
    pub fn is_f16(&self) -> bool {
        !self.k_pools_f16.is_empty()
    }

    pub fn free_pages(&self) -> usize {
        self.alloc.free_pages()
    }

    /// Total pages in the pool (the whole universe -- the largest run
    /// any allocation could ever receive, i.e. the un-fittability
    /// bound).
    pub fn total_pages(&self) -> usize {
        self.alloc.total_pages()
    }

    /// Largest CONTIGUOUS free run -- what an allocation can actually
    /// use (vs [`Self::free_pages`], the count).  Pool-pressure gates
    /// must use this (the 2026-12-08d admission-requeue storm: the
    /// count-based gate passed while the contiguous alloc failed).
    pub fn largest_free_run(&self) -> usize {
        self.alloc.largest_free_run()
    }

    pub fn allocated_pages(&self) -> usize {
        self.alloc.allocated_pages()
    }

    /// Allocate `pages` contiguous pages (raw allocator access).
    pub fn alloc_pages(&mut self, pages: usize) -> Option<crate::gpu_page_pool::Run> {
        self.alloc.alloc(pages)
    }

    /// [`Self::alloc_pages`] with worst-fit placement (from the largest
    /// free run) -- the serving paths' allocator: keeps large
    /// contiguous space large (anti-fragmentation; see
    /// [`crate::gpu_page_pool::PageRunAllocator::alloc_from_largest`]).
    pub fn alloc_pages_from_largest(&mut self, pages: usize) -> Option<crate::gpu_page_pool::Run> {
        self.alloc.alloc_from_largest(pages)
    }

    /// Free a raw run (coalescing).
    pub fn free_pages_alloc(&mut self, run: crate::gpu_page_pool::Run) {
        self.alloc.free(run);
    }

    /// Extend the run `[start, start+pages)` to `target_pages` in place
    /// when the adjacent pages are free.
    pub fn try_extend_run(&mut self, start: usize, pages: usize, target_pages: usize) -> bool {
        self.alloc.try_extend(start, pages, target_pages)
    }

    /// Allocate an EXACT run `[start, start+pages)` (the compaction
    /// path's destination -- take precisely the run the plan chose).
    pub fn alloc_pages_exact(
        &mut self,
        start: usize,
        pages: usize,
    ) -> Option<crate::gpu_page_pool::Run> {
        self.alloc.alloc_exact_at(start, pages)
    }

    /// Plan a single-victim compaction (the 2026-12-10 livelock
    /// follow-up): pick the live run whose relocation into an existing
    /// hole coalesces a `need`-page contiguous run.  `live` are the
    /// currently allocated runs (relocatable victims); pure -- does
    /// not mutate the pool.  See
    /// [`crate::gpu_page_pool::PageRunAllocator::plan_compaction`].
    pub fn plan_compaction(
        &self,
        live: &[crate::gpu_page_pool::Run],
        need: usize,
    ) -> Option<(crate::gpu_page_pool::Run, crate::gpu_page_pool::Run)> {
        self.alloc.plan_compaction(live, need)
    }

    /// Per-layer pool tensors (Arc clones; the whole pool, NOT the run).
    /// Empty for an f16 pool -- use [`Self::k_pool_tensors_f16`].
    pub fn k_pool_tensors(&self) -> Vec<Arc<Tensor<f32>>> {
        self.k_pools.clone()
    }

    pub fn v_pool_tensors(&self) -> Vec<Arc<Tensor<f32>>> {
        self.v_pools.clone()
    }

    /// Per-layer f16 pool tensors (empty for an f32/e4m3 pool).
    pub fn k_pool_tensors_f16(&self) -> Vec<Arc<Tensor<half::f16>>> {
        self.k_pools_f16.clone()
    }

    pub fn v_pool_tensors_f16(&self) -> Vec<Arc<Tensor<half::f16>>> {
        self.v_pools_f16.clone()
    }

    /// Per-layer e4m3 (u8) pool tensors (empty for f32/f16 pools).
    pub fn k_pool_tensors_e4m3(&self) -> Vec<Arc<Tensor<u8>>> {
        self.k_pools_e4m3.clone()
    }

    pub fn v_pool_tensors_e4m3(&self) -> Vec<Arc<Tensor<u8>>> {
        self.v_pools_e4m3.clone()
    }

    /// Allocate a contiguous run of `pages` pages and build its attention
    /// inputs.  `head_dim` must divide `kv_dim` (the rank-2 view rows are
    /// `token * n_kv_heads + kv_head`).
    pub fn alloc_run(&mut self, pages: usize, head_dim: usize) -> Option<GpuKvRun> {
        use cutile::tensor::Reshape;

        if head_dim == 0 || self.kv_dim % head_dim != 0 {
            return None;
        }
        // GpuKvRun carries f32 views -- f16/e4m3 pools use CutileKvCache::
        // new_pooled + the dtype twins instead.
        if self.dtype() != KvDtype::F32 {
            return None;
        }
        let run = self.alloc.alloc(pages)?;
        let rows = self.alloc.total_pages() * self.block_size * self.kv_dim / head_dim;
        let k_views = self
            .k_pools
            .iter()
            .map(|t| t.reshape(&[rows, head_dim]).ok())
            .collect::<Option<Vec<_>>>()?;
        let v_views = self
            .v_pools
            .iter()
            .map(|t| t.reshape(&[rows, head_dim]).ok())
            .collect::<Option<Vec<_>>>()?;
        // Affine table: block i of this run is physical page base+i.
        let table: Vec<i32> = (0..pages).map(|i| (run.start + i) as i32).collect();
        let block_table_dev: Arc<Tensor<i32>> = api::copy_host_vec_to_device(&Arc::new(table))
            .sync_on(&self.stream)
            .ok()?
            .reshape(&[pages, 1])
            .ok()?
            .into();
        let kv_len_dev: Arc<Tensor<i32>> = api::copy_host_vec_to_device(&Arc::new(vec![0i32]))
            .sync_on(&self.stream)
            .ok()?
            .into();
        Some(GpuKvRun {
            base_page: run.start,
            pages,
            k_views,
            v_views,
            block_table_dev,
            kv_len_dev,
            kv_dim: self.kv_dim,
            block_size: self.block_size,
            stream: self.stream.clone(),
        })
    }

    /// Return a run's pages to the pool (coalescing).  The run's views
    /// may outlive the free (Arc-shared storage) but must not be used
    /// for attention after the pages are reused.
    pub fn free_run(&mut self, run: &GpuKvRun) {
        self.alloc.free(crate::gpu_page_pool::Run {
            start: run.base_page,
            pages: run.pages,
        });
    }
}

impl GpuKvRun {
    pub fn base_page(&self) -> usize {
        self.base_page
    }

    pub fn pages(&self) -> usize {
        self.pages
    }

    /// Token capacity of the run.
    pub fn capacity_tokens(&self) -> usize {
        self.pages * self.block_size
    }

    /// Element offset of `token` within the flat pool (for raw-pointer
    /// access by contiguity-assuming readers: base pointer + this offset
    /// * 4 bytes).
    pub fn token_elem_offset(&self, token: usize) -> usize {
        self.base_page * self.block_size * self.kv_dim + token * self.kv_dim
    }

    /// Upload `k`/`v` host slices (`n * kv_dim` elements each) as `n`
    /// tokens starting at `token_offset` within the run (async,
    /// stream-ordered).
    pub fn upload_tokens(
        &self,
        layer: usize,
        token_offset: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KernelError> {
        let n = k.len() / self.kv_dim;
        debug_assert_eq!(v.len(), k.len());
        let base = self.token_elem_offset(token_offset);
        let kp = self.k_views[layer].device_pointer().cu_deviceptr();
        let vp = self.v_views[layer].device_pointer().cu_deviceptr();
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                kp + (base as u64) * 4,
                k.as_ptr(),
                n * self.kv_dim,
                &self.stream,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("pool k upload: {e}")))?;
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                vp + (base as u64) * 4,
                v.as_ptr(),
                n * self.kv_dim,
                &self.stream,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("pool v upload: {e}")))?;
        Ok(())
    }

    /// Attention inputs for `cutile_flash_attn_heads_paged` /
    /// `prefill_attention_device_paged`: (k view, v view, block table,
    /// kv_len scalar).  The kv_len VALUE is uploaded via async H2D
    /// (stream-ordered before the consuming launch); the scalar's pointer
    /// is stable across calls (CUDA-graph safe).
    pub fn paged_attn_inputs(
        &self,
        layer: usize,
        kv_len: usize,
    ) -> Result<
        (
            Arc<Tensor<f32>>,
            Arc<Tensor<f32>>,
            Arc<Tensor<i32>>,
            Arc<Tensor<i32>>,
        ),
        KernelError,
    > {
        let kv_len_i = kv_len as i32;
        unsafe {
            cuda_core::memcpy_htod_async::<i32>(
                self.kv_len_dev.device_pointer().cu_deviceptr(),
                &kv_len_i as *const i32,
                1,
                &self.stream,
            )
        }
        .map_err(|e| KernelError::InvalidConfig(format!("run kv_len H2D: {e}")))?;
        Ok((
            self.k_views[layer].clone(),
            self.v_views[layer].clone(),
            self.block_table_dev.clone(),
            self.kv_len_dev.clone(),
        ))
    }
}
