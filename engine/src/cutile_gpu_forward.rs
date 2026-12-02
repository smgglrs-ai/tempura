/// One shared-quantize snapshot buffer pair (see
/// `CutileGpuModel::quant_share_cache`). `gen` records which group last
/// quantized into these buffers; a lookup is a hit only when it matches
/// the current generation.
struct QuantShareEntry {
    gen: u64,
    qs: Arc<Tensor<u32>>,
    ds: Arc<Tensor<u32>>,
}

impl QuantShareEntry {
    fn new(rows: usize, k: usize, stream: &Arc<Stream>) -> Self {
        // Capacity rounds up to a multiple of 128 rows: the mmq kernel's
        // smem staging reads J (32..128) tokens per tile regardless of the
        // window's valid row count -- a tail window (e.g. rows=45) must
        // still back ceil(rows/J)*J rows of reads (masked, but they must
        // be IN-BOUNDS; the old shared pool was sized min(m,128) and so
        // was, an exactly-rows buffer is not).
        let cap = rows.div_ceil(128) * 128;
        Self {
            // Never matches a live generation: a freshly-allocated entry
            // must MISS (quantize) on first use -- gen 0 would collide
            // with the counter's initial value and silently replay the
            // zero-filled buffers (found via the pp128 fingerprint shift:
            // layer 0's QKV ran on zeros; MMLU/ppl stayed deceptively
            // close at 96.8%/1.0065).
            gen: u64::MAX,
            qs: Arc::new(
                api::zeros::<u32>(&[cap * k / 4])
                    .sync_on(stream)
                    .expect("quant_share: qs alloc"),
            ),
            ds: Arc::new(
                api::zeros::<u32>(&[cap * k.div_ceil(32)])
                    .sync_on(stream)
                    .expect("quant_share: ds alloc"),
            ),
        }
    }

    /// Grow to a larger window for the same key (a later forward with a
    /// bigger final chunk). Forces a re-quantize via the never-matching
    /// sentinel generation.
    fn grow(&mut self, rows: usize, k: usize, stream: &Arc<Stream>) {
        let cap = rows.div_ceil(128) * 128;
        self.qs = Arc::new(
            api::zeros::<u32>(&[cap * k / 4])
                .sync_on(stream)
                .expect("quant_share: qs grow"),
        );
        self.ds = Arc::new(
            api::zeros::<u32>(&[cap * k.div_ceil(32)])
                .sync_on(stream)
                .expect("quant_share: ds grow"),
        );
        self.gen = u64::MAX;
    }
}

/// Fused GPU forward pass for the transformer.
///
/// All projection weight matrices are dequantized once at load time and uploaded to the GPU.
/// Activations flow device-to-device across all projection GEMMs within each layer.
///
/// Key invariant: whenever `gemm_d2d` is called the activation tensor MUST already have
/// exactly `dw.k_pad` columns.  Callers ensure this by uploading activations pre-padded
/// (via `to_device_padded`) so that `gemm_d2d` never has to download, re-pad, and
/// re-upload the activation.
///
/// The two remaining explicit pad steps per layer are:
///   - normed   -> h_pad   (one `to_device_padded` call, used for Q, K, V)
///   - normed2  -> h_pad   (one `to_device_padded` call, used for gate, up)
///   - gatexup  -> inter_pad (one `to_device_padded` call, used for down)
///   - attn_out -> q_pad   (one from_device + one to_device_padded, for O projection)
///
/// CPU operations that still require a host round-trip per layer: two residual
/// adds (O-proj and down-proj outputs) and one K download for the KV-cache host
/// mirror.  RMSNorm, RoPE, and SiLU-gated MLP all run entirely on device.
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::Arc;

use cuda_core::sys::CUdeviceptr;
use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel, ToHostVec};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use tempura_kernels::cutile_elementwise::CutileElementwise;
use tempura_kernels::cutile_flash_attention::{CutileFlashAttention, PrefillAttnScratch};
use tempura_kernels::cutile_matmul::CutileMatMul;
use tempura_kernels::cutile_quantized_gemm::{
    CutileQ2Gemv, CutileQ4Gemv, CutileQ6kGemv, Q2_0_PACKED_U32S, Q2_0_QK,
    Q4K_PACKED_U32S, Q6K_PACKED_U32S, Q6K_QK,
};
use tempura_kernels::cutile_rmsnorm::{CutileRmsNorm, RmsnormScratch};
use tempura_kernels::cutile_rope::{CutileRoPE, RopeScratch};
use tempura_kernels::kv_scatter_write::KvScatterWrite;
use tempura_kernels::mxfp4_dispatch::MxfpGemm;
use tempura_kernels::oxide_decode_attn_host::OxideDecodeAttn;
use tempura_kernels::oxide_q2_gemv_host::OxideQ2Gemv;
use tempura_kernels::oxide_q4k_gemv_host::OxideQ4kGemv;
use tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv;
use tempura_kernels::{Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE};

use crate::config::ModelConfig;
use crate::cutile_kv_cache::CutileKvCache;
use crate::weights::QuantizedWeights;

/// RAII wrapper for a CUDA graph executable.
///
/// The exec is replayed each decode step via `cuGraphLaunch`.  All per-step
/// scalars (kv_len, position, KV write offset) are read from DEVICE memory at
/// execution time -- the oxide attention kernels read `d_kv_len`, the
/// scatter-write kernel reads `d_kv_write_offset`, and the RoPE row gather
/// reads `d_positions` -- so no graph node parameters ever need patching and
/// no `cuGraphExecUpdate_v2` is required.
///
/// KV-cache device pointers are baked at capture and validated on every
/// replay: a different cache object (new session, fresh-cache bench pass)
/// invalidates the graph and forces a re-capture.
struct DecodeGraph {
    cu_exec: cuda_core::sys::CUgraphExec,
    cu_graph: cuda_core::sys::CUgraph, // kept alive; node handles reference it
    device: Arc<cuda_core::Device>,
    /// KV-cache device pointers captured at graph creation, per layer.
    captured_k_ptrs: Vec<u64>,
    captured_v_ptrs: Vec<u64>,
    /// KV-cache capacity generation at capture time: pooled caches GROW
    /// in place (same pointers, bigger run -- scratch/grid sized for the
    /// captured capacity go stale).  Bumped by every ensure_capacity.
    captured_capacity_gen: usize,
}

/// CUDA graph for the prefill chunk's layer loop (m > 1). Captured on the
/// SECOND call with the same (seq_len, positions) key; replayed on the
/// third and subsequent calls. Eliminates ~800 individual cuLaunchKernel
/// submissions (measured ~0.6ms of host dispatch per chunk, nsys
/// 2026-10-29).
struct PrefillGraph {
    cu_exec: cuda_core::sys::CUgraphExec,
    cu_graph: cuda_core::sys::CUgraph,
    device: Arc<cuda_core::Device>,
    /// Graph key: chunk size + rope positions (determines cos/sin and KV
    /// write offsets). A mismatch requires re-capture.
    seq_len: usize,
    positions: Vec<u32>,
    /// KV-cache device pointers (stale pointers require re-capture).
    captured_k_ptrs: Vec<u64>,
    captured_v_ptrs: Vec<u64>,
    /// The final hidden-state device tensor after the layer loop -- on
    /// replay, the graph writes to this same address; the final norm +
    /// lm_head read from it outside the graph.
    hidden_out: Arc<Tensor<f32>>,
}

impl Drop for PrefillGraph {
    fn drop(&mut self) {
        let _ = self.device.primary_context().and_then(|c| c.bind_to_thread());
        if !self.cu_exec.is_null() {
            let _ = unsafe { cuda_core::sys::cuGraphExecDestroy(self.cu_exec) };
        }
        if !self.cu_graph.is_null() {
            let _ = unsafe { cuda_core::sys::cuGraphDestroy(self.cu_graph) };
        }
    }
}

// SAFETY: the exec handle is only ever used from a single inference thread.
unsafe impl Send for PrefillGraph {}
unsafe impl Sync for PrefillGraph {}

impl Drop for DecodeGraph {
    fn drop(&mut self) {
        let _ = self.device.primary_context().and_then(|c| c.bind_to_thread());
        if !self.cu_exec.is_null() {
            let _ = unsafe { cuda_core::sys::cuGraphExecDestroy(self.cu_exec) };
        }
        if !self.cu_graph.is_null() {
            let _ = unsafe { cuda_core::sys::cuGraphDestroy(self.cu_graph) };
        }
    }
}

// SAFETY: the exec handle is only ever used from a single inference thread.
unsafe impl Send for DecodeGraph {}
unsafe impl Sync for DecodeGraph {}

/// Which numerics contract `forward_decode_inner` must honor.
///
/// `Wrapper` is the single-seq CUDA-graph path used by the wrapper's own
/// session cache: it prefers the split-K attention (faster grid fill; NOT
/// bit-identical to kpar, ~1e-6) and the fused gate+up SiLU GEMV.
///
/// `PooledM1` is the serving m=1 graph route over a POOLED run: it must be
/// BIT-IDENTICAL to the generic no-graph batch path at m=1 (the
/// composition-invariance requirement -- a session decoded alone must
/// produce the same logits as the same session decoded inside a batch).
/// It therefore uses the per-row kpar attention twins (never splitk),
/// separate gate/up GEMVs + silu_mul (never the fused kernel), and the
/// dtype scatter-write twins for the KV append.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodeInnerMode {
    Wrapper,
    PooledM1,
}

// BK must be a multiple that divides all standard hidden / intermediate
// dimensions (4096, 11008, 14336, ...).  16 matches the tiling constant used
// inside CutileMatMul::forward_bt_device_to_device.
const BK: usize = 16;

// BN_GEMV: number of output neurons computed per GPU program in the multi-output
// quantized GEMV kernels (cutile_q*_gemv_bn).  Matches a CUDA warp (32 threads)
// so each program covers exactly one warp's worth of outputs, maximising occupancy.
// Standard transformer dimensions (4096, 8192, 11008, 14336, ...) are all multiples
// of 32, so this value works for all projection shapes we encounter.
const BN_GEMV: usize = 32;

/// A projection weight tensor resident on the GPU with shape metadata.
struct DeviceWeight {
    /// Pre-uploaded f32 tensor on the GPU, shaped [n, k_pad].
    tensor: Arc<Tensor<f32>>,
    /// Number of output rows (the "N" in z[M,N] = a[M,K] @ b[N,K]^T).
    n: usize,
    #[allow(dead_code)]
    k_raw: usize,
    /// Padded K actually stored on the GPU (multiple of BK, power-of-2).
    k_pad: usize,
}

/// Q2_0 quantized weight tensor resident on the GPU.
///
/// Packed format: [n x k_blocks x Q2_0_PACKED_U32S] u32 elements.
/// Each block of 64 elements (UPSTREAM ggml Q2_0, the Bonsai 2 format)
/// occupies 5 u32 slots:
///   slot 0      : f32 bits of block scale (f16 -> f32 at upload time)
///   slots 1..=4 : 4 u32 words of 2-bit packed weights (16 values per u32;
///                 the raw on-disk qs bytes as LE u32 words)
/// Dequant in kernel: (q - 1) x scale, q in {0,1,2,3}.
struct DeviceWeightQ2 {
    /// Packed u32 tensor on GPU, flat shape [n x k_blocks x Q2_0_PACKED_U32S].
    tensor: Arc<Tensor<u32>>,
    /// Number of output neurons.
    n: usize,
    /// Number of Q2_0 blocks per row (= k / Q2_0_QK).
    k_blocks: usize,
}

/// Q6_K quantized weight tensor resident on the GPU.
///
/// Packed format: [n x k_blocks x Q6K_PACKED_U32S] u32 elements (53 u32/block, native ql+qh).
/// Each block of 256 elements occupies 81 u32 slots:
///   slot 0       : f32 bits of block super-scale d (f16 -> f32 at upload)
///   slots 1..17  : f32 bits of 16 per-group scales (i8 -> f32 at upload)
///   slots 17..81 : 64 u32 words, each holding 4 q_full bytes (values 0..63)
/// Dequant in kernel: d x scale[group] x (q_full ??? 32), group = element_idx / 16.
struct DeviceWeightQ6K {
    /// Packed u32 tensor on GPU, flat shape [n x k_blocks x Q6K_PACKED_U32S].
    tensor: Arc<Tensor<u32>>,
    /// Number of output neurons.
    n: usize,
    /// Number of Q6_K blocks per row (= k / Q6K_QK).
    k_blocks: usize,
}

/// Q4_K quantized weight tensor resident on the GPU.
///
/// Packed format: [n x k_blocks x Q4K_PACKED_U32S] u32 elements.
/// Each block of 256 elements occupies 42 u32 slots:
///   slot 0       : f32 bits of d (super-scale, f16 -> f32)
///   slot 1       : f32 bits of dmin (super-min, f16 -> f32)
///   slots 2..6   : sc[2*j] | (sc[2*j+1]<<8) for j=0..4 (unpacked 6-bit -> 8-bit scales)
///   slots 6..10  : m[2*j]  | (m[2*j+1]<<8)  for j=0..4 (unpacked 6-bit -> 8-bit mins)
///   slots 10..42 : 32 u32 words of packed nibble bytes (128 bytes total)
/// Dequant in kernel: w[j*64+l] = d*sc[2*j]*lo_nibble - dmin*m[2*j]
///                    w[j*64+l+32] = d*sc[2*j+1]*hi_nibble - dmin*m[2*j+1]
struct DeviceWeightQ4K {
    /// Packed u32 tensor on GPU, flat shape [n x k_blocks x (42 or 36)].
    tensor: Arc<Tensor<u32>>,
    /// Number of output neurons.
    n: usize,
    /// Number of Q4_K blocks per row (= k / Q4K_BLOCK_SIZE).
    k_blocks: usize,
    /// True when `tensor` holds the RAW GGUF 36-u32 block format (chosen
    /// when the oxide kernel's `uses_raw_gguf` is set).  The cuTile
    /// `cutile_q4k_gemv` fallback kernel consumes ONLY the repacked
    /// 42-u32 format -- feeding it raw-format weights reads out of
    /// bounds (found by compute-sanitizer 2026-11-12: every program with
    /// pid_n >= 6*n/7 indexes past the tensor; cuda-oxide a0a4dc78a
    /// traps on partition OOB where older versions silently read
    /// garbage).
    uses_raw_gguf: bool,
}

/// MXFP4-quantized projection weight in E2M1 packed nibble + UE8M0 block-scale format.
///
/// Each row has `k_blocks32` blocks of 32 elements:
///   - 16 packed E2M1 bytes per block (2 nibbles/byte, lo nibble first)
///   - 1 UE8M0 scale byte per block (scale = 2^(e-127))
///
/// GPU layout:
///   - `packed` tensor shape: [n * k_blocks32 * 16] u8 (E2M1 nibbles)
///   - `scales` tensor shape: [n * k_blocks32]      u8 (UE8M0 scales)
///
/// Per 256-element superblock: 128 + 8 = 136 bytes (vs Q4K 168 bytes, 19% smaller).
struct DeviceWeightMxfp4 {
    /// Packed E2M1 nibbles, flat shape [n * k_blocks32 * 16].
    packed: Arc<Tensor<u8>>,
    /// UE8M0 block scales, flat shape [n * k_blocks32].
    scales: Arc<Tensor<u8>>,
    /// Number of output neurons.
    n: usize,
    /// Number of 32-element blocks per row (= k / 32).
    k_blocks32: usize,
}

/// MXFP4-quantized projection weight in tiled kernel layout for mxf4_batch_gemm_tiled.
///
/// Packed E2M1 nibbles: [N][K/2] bytes, row-major.
/// Tile scales (b_scales): [(N/8)][(K/32)] bytes = [n8_tiles][k32_blocks].
///   Each scale covers all 8 n-rows x 32 k-cols in the tile.
///   Kernel index: b_scale_base = tile_n * k32_blocks + k32_idx.
struct DeviceWeightMxfp4Tiled {
    /// Packed E2M1 nibbles, flat [n * k/2] u8.
    packed: Arc<Tensor<u8>>,
    /// UE8M0 tile scales, flat [(n/8) * (k/32)] u8.
    tiled_scales: Arc<Tensor<u8>>,
    /// Number of output neurons (N).
    n: usize,
    /// Input feature dimension (K).
    k: usize,
}

fn next_pow2(x: usize) -> usize {
    if x <= 1 {
        return 1;
    }
    1usize << (usize::BITS - (x - 1).leading_zeros()) as usize
}

/// IEEE 754 f16 bit pattern -> f32 (used in the Q2_0 upload path).
#[inline(always)]
fn f16_bits_to_f32_inline(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = exp;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e = e.wrapping_sub(1);
        }
        f &= 0x3ff;
        // Subnormals push e below 0 (wrapping); the two's-complement sum
        // reproduces the correct f32 exponent bits -- keep it wrapping so
        // debug builds don't panic (Qwen2.5 imatrix scales hit this).
        let f32_exp = 113u32.wrapping_add(e);
        f32::from_bits((sign << 31) | (f32_exp << 23) | (f << 13))
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits((sign << 31) | (0xff << 23))
        } else {
            f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13))
        }
    } else {
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (frac << 13))
    }
}

// Scratch-pool slot indices -- one pre-allocated decode output buffer per projection.
// Each slot is reclaimed between layers because the previous caller's Arc is dropped
// at the end of each loop body before the next layer's gemm_d2d_slot call.
const SLOT_Q: usize = 0;
const SLOT_K: usize = 1;
const SLOT_V: usize = 2;
const SLOT_O: usize = 3;
const SLOT_GATE: usize = 4;

/// Fused-epilogue flavor for the MXFP4 prefill GEMM (see
/// `gemm_mxfp4_prefill_ep`).
enum PrefillEpilogue<'a> {
    None,
    /// UP projection: C = silu(gate) * up.
    Silu(&'a Arc<Tensor<f32>>),
    /// DOWN projection: C = acc + residual.
    AddRes(&'a Arc<Tensor<f32>>),
}

const SLOT_UP: usize = 5;
const SLOT_DOWN: usize = 6;
const SLOT_LOGITS: usize = 7;
// EAGLE-3 head slots (see eagle.rs / the `eagle_*` methods): dedicated so
// the head's eager GEMVs never contend with slot tensors the captured
// decode graphs hold references to (a shared slot would fail
// Arc::try_unwrap and silently fall to the allocating sync GEMM).
const SLOT_EAGLE_FC: usize = 8;
const SLOT_EAGLE_Q: usize = 9;
const SLOT_EAGLE_K: usize = 10;
const SLOT_EAGLE_V: usize = 11;
const SLOT_EAGLE_O: usize = 12;
const SLOT_EAGLE_GATE: usize = 13;
const SLOT_EAGLE_UP: usize = 14;
const SLOT_EAGLE_DOWN: usize = 15;
const SLOT_EAGLE_LOGITS: usize = 16;
const SLOT_EAGLE_FC_OUT: usize = 17;
// GDN sublayer slots (gdn-kernel round): QKV/beta_alpha are consumed by
// the conv/gates kernels while still live; the gate (z) output lives
// until the norm+z kernel AFTER the recurrence -- dedicated slots keep
// the (slot, n, m)-keyed pools from aliasing (the mla lesson).
const SLOT_GDN_QKV: usize = 18;
const SLOT_GDN_INPROJ: usize = 19;
const SLOT_GDN_GATE: usize = 20;
const SLOT_GDN_ALPHA: usize = 21;
const SLOT_GDN_BA: usize = 22;
const SLOT_GDN_BETA: usize = 23;
const SLOT_GDN_OUT: usize = 24;
const NUM_SLOTS: usize = 25;

/// Decode-class tap capacity: rows of the largest batch whose taps stay
/// valid (a plain multi-client batch decode at m larger than this leaves
/// the taps stale and eagle sessions in it stop speculating).
pub(crate) const EAGLE_TAP_MAX_ROWS: usize = 32;
/// Prefill tap capacity: one 512-token chunk.
pub(crate) const EAGLE_PREFILL_TAP_MAX_ROWS: usize = 512;

/// GPU-resident EAGLE-3 head state: weights uploaded under `eagle.*`
/// names into the model's Q6K / norm maps, host-side embed table + vocab
/// mapping, the hidden-state taps, and the per-row draft scratch.
pub(crate) struct EagleGpuState {
    pub cfg: crate::eagle::Eagle3Config,
    pub h: usize,
    pub h_pad: usize,
    pub q_dim: usize,
    pub q_pad: usize,
    pub kv_dim: usize,
    pub kv_pad: usize,
    pub inter: usize,
    pub inter_pad: usize,
    pub embed_bf16: Vec<u8>,
    pub d2t: Vec<i64>,
    /// [3][EAGLE_TAP_MAX_ROWS * h] -- row r of tap layer li holds the
    /// target's hidden state entering tap_layers[li] for batch row r.
    pub tap_decode: [Arc<Tensor<f32>>; 3],
    /// [3][EAGLE_PREFILL_TAP_MAX_ROWS * h]
    pub tap_prefill: [Arc<Tensor<f32>>; 3],
    pub tap_layers: [usize; 3],
    /// Bumped on every tap write; rows == 0 marks a skipped (too large)
    /// write so the engine can detect staleness.
    pub tap_rows: Cell<usize>,
    // -- per-row (m=1) head scratch, all stable buffers --
    pub s_embed: Arc<Tensor<f32>>,
    /// qkv input cat [2 * h_pad]
    pub s_cat: Arc<Tensor<f32>>,
    pub s_q: Arc<Tensor<f32>>,
    pub s_k: Arc<Tensor<f32>>,
    pub s_v: Arc<Tensor<f32>>,
    pub s_attn_out: Arc<Tensor<f32>>,
    /// hidden-half staging + the two ping-pong carried hiddens
    pub s_hidden: [Arc<Tensor<f32>>; 2],
    /// residual staging [h_pad]
    pub s_res: Arc<Tensor<f32>>,
    /// gate-projection staging [inter] (shared-kpar-scratch discipline)
    pub s_gate: Arc<Tensor<f32>>,
    /// fused fc input staging [3 * h]
    pub s_fc_in: Arc<Tensor<f32>>,
    /// teacher-row fused-hidden staging [h_pad]
    pub s_t_hidden_row: Arc<Tensor<f32>>,
    pub d_kv_len: Arc<Tensor<f32>>,
    pub argmax_out: Arc<Tensor<u32>>,
    /// m-row staging: [m * h_pad] embeds, [m * 2h_pad] cat, [m * h]
    /// fused-hidden, [m * h] residual keeps.
    pub t_embed: RefCell<HashMap<usize, Arc<Tensor<f32>>>>,
    pub t_cat: RefCell<HashMap<usize, Arc<Tensor<f32>>>>,
    pub t_fc_in: RefCell<HashMap<usize, Arc<Tensor<f32>>>>,
    pub t_hidden: RefCell<HashMap<usize, Arc<Tensor<f32>>>>,
    pub t_res: RefCell<HashMap<usize, Arc<Tensor<f32>>>>,
    pub t_o_pad: RefCell<HashMap<usize, Arc<Tensor<f32>>>>,
    /// m-row RMSNorm + silu + add scratch (keyed by m like NoGraphBatchScratch).
    pub t_norm_scratch: RefCell<HashMap<usize, RmsnormScratch>>,
    pub t_norm2_scratch: RefCell<HashMap<usize, RmsnormScratch>>,
    pub t_silu: RefCell<HashMap<usize, Option<Arc<Tensor<f32>>>>>,
    pub t_add1: RefCell<HashMap<usize, Option<Arc<Tensor<f32>>>>>,
    pub t_add2: RefCell<HashMap<usize, Option<Arc<Tensor<f32>>>>>,
}

/// Prefill precision fork (DEFAULT DECISION 2026-11-21: the default is
/// EXACT). `TEMPURA_PREFILL_PRECISION=mxfp4` opts back into the MXFP4
/// tensor-core fast path for quality-insensitive bulk prefill (its E2M1
/// activation quant + Q6K->MXFP4 double-quantization concentrate a
/// rel~0.1 logit band: MMLU 48.8% vs CPU 61.6% -- quality-FAILING for
/// eval-class work). The exact route (mmq-structured int8 tensor-core
/// kernels, MMLU 62.4-63.6% / agreement 96.4-96.8%, ppl ratio ~0.998 of
/// llama.cpp -- BETTER quality than llama.cpp's own default path) reached
/// 5584 tok/s pp128 = 1.31x of llama.cpp's 7335 at reference quality
/// (2026-11-21, after the q4k + q6k mmq k-splits), which collapsed the
/// fork's remaining value: reference quality is now the default and the
/// MXFP4 path is the opt-in.
fn prefill_precision_exact() -> bool {
    std::env::var("TEMPURA_PREFILL_PRECISION").as_deref() != Ok("mxfp4")
}

/// Per-request row buffers for the no-graph ragged batch decode path.
struct NoGraphRowBufs {
    /// [q_pad] Q slice (tail beyond q_dim stays zero, as with the fresh
    /// `api::zeros` this replaces).
    q_r: Arc<Tensor<f32>>,
    /// [kv_pad] K slice.
    k_r: Arc<Tensor<f32>>,
    /// [kv_pad] V slice.
    v_r: Arc<Tensor<f32>>,
    /// [q_dim] Q after RoPE, copied out of the shared rope scratch.
    q_rot: Arc<Tensor<f32>>,
    /// [q_dim] per-request attention output (attention fallback).
    attn_out_r: Arc<Tensor<f32>>,
}

impl Clone for NoGraphRowBufs {
    fn clone(&self) -> Self {
        Self {
            q_r: self.q_r.clone(),
            k_r: self.k_r.clone(),
            v_r: self.v_r.clone(),
            q_rot: self.q_rot.clone(),
            attn_out_r: self.attn_out_r.clone(),
        }
    }
}

/// Scratch pool for the no-graph ragged batch decode path
/// (`forward_batch_decode`'s generic fallback -- the serving path).
///
/// Everything is cached by batch size m: ragged serving steps vary m call to
/// call, and the underlying scratch users size-check exactly, so a single
/// entry would realloc (a full stream sync) on every m change.  m is bounded
/// by the client count, so the pool stays small.
///
/// Reusing these buffers is numerics-neutral: every buffer is either fully
/// overwritten before each use (stream-ordered D->D copies / kernel writes)
/// or its pad tail provably stays zero, matching the fresh `api::zeros`
/// allocations this pool replaces.  What it removes is the ~3000 blocking
/// `api::zeros(...).sync_on(...)` calls (= full cuStreamSynchronize + alloc)
/// per step at m=6 that made the no-graph path run ~0.5-0.7 s/step.
#[derive(Default)]
struct NoGraphBatchScratch {
    /// Per-slot GEMM output rows [m * n], keyed (slot, n, m).  One buffer per
    /// key is safe across layers and steps: same-stream ordering guarantees
    /// the previous consumer of a slot's output finished reading before the
    /// next layer's same-slot GEMV writes it, and no consumer of a projection
    /// output outlives its layer (lm_head logits are downloaded before the
    /// next step's SLOT_LOGITS write).
    gemm_out: std::collections::HashMap<(usize, usize, usize), Arc<Tensor<f32>>>,
    /// Per-slot activation row [row_stride], keyed (slot, row_stride).  Fully
    /// overwritten by the D->D row slice before the row's GEMV reads it.
    a_row: std::collections::HashMap<(usize, usize), Arc<Tensor<f32>>>,
    /// Per-request row buffer sets, keyed m.
    rows: std::collections::HashMap<usize, Vec<NoGraphRowBufs>>,
    /// Attention output concat [m * q_dim], keyed m.
    attn_out: std::collections::HashMap<usize, Arc<Tensor<f32>>>,
    /// Batch attention Q concat [m * q_dim], keyed m (oxide batch kernel path).
    q_batch: std::collections::HashMap<usize, Arc<Tensor<f32>>>,
    /// RMSNorm scratch per (site, m): site 0 = input_layernorm,
    /// 1 = post_attention_layernorm, 2 = final norm.
    rms: std::collections::HashMap<(usize, usize), RmsnormScratch>,
    /// SiLU/GeGLU gated-multiply output scratch, keyed m.
    silu: std::collections::HashMap<usize, Option<Arc<Tensor<f32>>>>,
    /// FFN inter padding buffer [m * inter_pad], keyed m (tail stays zero).
    inter_pad: std::collections::HashMap<usize, Arc<Tensor<f32>>>,
    /// Residual-add ping-pong buffers [m * h_pad], keyed m.  Two buffers so
    /// the add kernel's output never aliases its `a` input (the live hidden
    /// state); the sides alternate across the two adds per layer.
    hidden: std::collections::HashMap<usize, [Option<Arc<Tensor<f32>>>; 2]>,
    /// Batch-attention device arrays, keyed m: [m] u64 K run bases, [m] u64
    /// V run bases, [m] i32 kv_lens.  Uploaded per layer per step (async,
    /// main stream) from the host staging vectors below; stable device
    /// addresses for the life of the m-batch.
    batch_k_ptrs: std::collections::HashMap<usize, Arc<Tensor<u64>>>,
    batch_v_ptrs: std::collections::HashMap<usize, Arc<Tensor<u64>>>,
    batch_kv_lens: std::collections::HashMap<usize, Arc<Tensor<i32>>>,
    /// Host staging for the batch-attention array uploads (grow-only; a
    /// pending pageable async copy needs a stable source address -- the
    /// kv_len_stage lesson).
    batch_k_stage: Vec<u64>,
    batch_v_stage: Vec<u64>,
    batch_kv_len_stage: Vec<i32>,
    /// GPU greedy-argmax packed outputs [2 * m] u32, keyed m (one packed
    /// (key<<32)|idx u64 per row; re-zeroed by cuMemsetD32Async per step).
    argmax_out: std::collections::HashMap<usize, Arc<Tensor<u32>>>,
    /// Q4K batch kpar8 Q8_1 scratch, keyed (k, rows): x_qs [rows * k / 4] u32
    /// + x_ds [rows * k_blocks * 8] u32 for the sm_120 batch kpar8 GEMM
    /// (rows = min(m, 16) -- the kernel's smem row capacity). Keyed with the
    /// chunk rows, NOT m, so an m=17 batch's second chunk reuses the 16-row
    /// entry. Written fully by the quantize kernel before the GEMM reads it.
    q4k_batch_qs: std::collections::HashMap<(usize, usize), Arc<Tensor<u32>>>,
    q4k_batch_ds: std::collections::HashMap<(usize, usize), Arc<Tensor<u32>>>,
    /// Q4K mmq grid.z k-split partials [splits * m * n] f32, keyed
    /// (splits, m, n) -- written by the split CTAs, read by the
    /// fixed-order reduce entry in the same stream (no host sync needed
    /// between them).
    q4k_mmq_partials: std::collections::HashMap<(usize, usize, usize), Arc<Tensor<f32>>>,
    /// Q6K mmq grid.z k-split partials [splits * m * n] f32, keyed
    /// (splits, m, n) -- same contract as the q4k pool.
    q6k_mmq_partials: std::collections::HashMap<(usize, usize, usize), Arc<Tensor<f32>>>,
    /// GLU-fused q4k mmq k-split partials (gate, up), each
    /// [splits * m * n] f32, keyed (splits, m, n) -- written by the fused
    /// split CTAs, read by the fused GLU reduce in the same stream.
    q4k_mmq_glu_partials:
        std::collections::HashMap<(usize, usize, usize), (Arc<Tensor<f32>>, Arc<Tensor<f32>>)>,
    /// Q4K batch compact activation rows [m * k] f32, keyed (slot, k, m) --
    /// the row-strided GEMM input repacked to contiguous rows when
    /// row_stride != k. Fully overwritten by D->D row copies in stream order.
    q4k_batch_act: std::collections::HashMap<(usize, usize, usize), Arc<Tensor<f32>>>,
    /// Batched-RoPE state per m (TEMPURA_NO_BATCH_ROPE bisects the route
    /// off): shared by the generic no-graph path AND the m>=2 ragged graph
    /// body so the two routes run the SAME kernels on the SAME buffers.
    rope_batch: std::collections::HashMap<usize, RopeBatchState>,
}

/// Per-m device arrays + reclaimed buffers for the batched per-row RoPE
/// route (one rope launch for the whole batch instead of m x 2 per-request
/// launches + 3m extraction slices + 2m copy-outs per layer).
///
/// Buffer addresses are stable for the life of the m-entry (grow-only map,
/// try_unwrap reclaim), so the captured ragged graphs can bake them.
/// Everything the kernels read per step (positions, write offsets, scatter
/// src pointers) lives in device arrays refreshed H->D outside the graph.
struct RopeBatchState {
    /// [m] f32 bit-encoded positions (the gather_row_by_device_pos
    /// convention: the i32 bit pattern is the position).
    d_positions: Arc<Tensor<f32>>,
    /// [m] i32 per-row KV write offsets (each session's kv_len).
    d_write_offs: Arc<Tensor<i32>>,
    /// [m * half] per-row gathered cos/sin table rows (refreshed per step
    /// by 2m d2d_gather_row launches reading d_positions).
    cos_rows: Arc<Tensor<f32>>,
    sin_rows: Arc<Tensor<f32>>,
    /// Reclaimed batched-rope outputs: Q [m * q_dim], K [m * kv_dim]
    /// (contiguous interleaved rows; the K rows are the scatter source).
    q_z: Option<Arc<Tensor<f32>>>,
    k_z: Option<Arc<Tensor<f32>>>,
    /// V extraction staging [m * kv_dim] (raw D->D rows from the strided
    /// projection output; the scatter source).
    v_batch: Arc<Tensor<f32>>,
    /// [m] u64 scatter src pointer arrays (k_z / v_batch row addresses).
    k_src_ptrs: Arc<Tensor<u64>>,
    v_src_ptrs: Arc<Tensor<u64>>,
    // -- host staging (stable addresses for async H2D) --
    pos_stage: Vec<f32>,
    off_stage: Vec<i32>,
    ksrc_stage: Vec<u64>,
    vsrc_stage: Vec<u64>,
}

/// Device arrays + host staging for the ragged (position-synced) batch
/// CUDA-graph route (`m >= 2`, f16/e4m3 pools).
///
/// Every per-step value the captured graph consumes is read from DEVICE
/// memory at execution time; this struct holds those stable device arrays
/// (allocated once, addresses baked into the captured graphs) plus the
/// grow-only host staging vectors the async H->D uploads copy from (the
/// kv_len_stage lesson: a pending pageable async copy needs a stable
/// source address).
struct RaggedGraphState {
    /// The logits output buffer per captured `(m, dtype)` graph (the body's
    /// lm_head batch GEMV destination -- `gemm_out[(SLOT_LOGITS, vocab, m)]`
    /// for quantized lm_heads, the SLOT_LOGITS scratch otherwise).
    logits: RefCell<std::collections::HashMap<(usize, u8), Arc<Tensor<f32>>>>,
    // -- host staging (grow-only, stable addresses for async H2D) --
    hidden_stage: RefCell<Vec<f32>>,
    kvlen_stage: RefCell<Vec<i32>>,
    /// `[num_layers * m]` per-layer K/V run base pointers, one upload.
    kptr_stage: RefCell<Vec<u64>>,
    vptr_stage: RefCell<Vec<u64>>,
}

/// Transformer with all projection weights pre-uploaded to the GPU.
///
/// Create once with [`CutileGpuModel::from_quantized`] at model load time, then call
/// [`CutileGpuModel::forward`] for each inference step.
/// Gemma-4 (text) GPU state: per-layer plumbing the Llama-shaped paths do
/// not carry. Present iff `config.gemma4` -- every other arch leaves this
/// None and takes the existing paths unchanged.
struct G4State {
    ple_dim: usize,
    head_dim_swa: usize,
    head_dim_full: usize,
    /// n_kv_heads * max(head_dim) -- the uniform pool stride (SWA rows are
    /// zero-padded up to it; see CutileKvCache::effective_dims).
    kv_dim_pool: usize,
    /// Per-layer layer_output_scale (None = 1.0).
    layer_output_scales: Vec<Option<f32>>,
    // RoPE scratch per (tensor, class): SWA layers rotate all head_dim_swa
    // pairs at theta_swa; full layers rotate head_dim_full pairs at the
    // global theta with the tail frozen (forward_device_scratch_freeze).
    rope_q_swa: RefCell<RopeScratch>,
    rope_k_swa: RefCell<RopeScratch>,
    rope_q_full: RefCell<RopeScratch>,
    rope_k_full: RefCell<RopeScratch>,
    // Per-head RMSNorm scratch, keyed (role, class): q/k weighted, V
    // unweighted (ones weight). Blocks = m*n_heads (q) / m*n_kv (k, v).
    qnorm_swa: RefCell<RmsnormScratch>,
    qnorm_full: RefCell<RmsnormScratch>,
    knorm_swa: RefCell<RmsnormScratch>,
    knorm_full: RefCell<RmsnormScratch>,
    vnorm_swa: RefCell<RmsnormScratch>,
    vnorm_full: RefCell<RmsnormScratch>,
    // PLE projection norm (blocks m*n_layers of ple, folded 1/sqrt2 weights).
    ple_norm: RefCell<RmsnormScratch>,
    /// PLE per-layer-input tensor on device [m * ple_total], cached by the
    /// token-id slice (recomputed per prefill chunk, reused across layers).
    ple_indevice: RefCell<Option<(Vec<u32>, Arc<Tensor<f32>>)>>,
    /// SWA q pad buffer [m, n_heads*head_dim_full].
    q_pad_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// SWA K/V staging [m, kv_dim_pool] (zero-padded per call).
    k_stage: RefCell<Option<Arc<Tensor<f32>>>>,
    v_stage: RefCell<Option<Arc<Tensor<f32>>>>,
    /// SWA attention-out compaction [m, n_heads*head_dim_swa].
    attn_gather_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// PLE layer-slice gather dst [m * ple].
    ple_slice_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// layer_output_scale apply buffer [m * h_pad].
    scale_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// gelu_mul outputs keyed by width (per-layer FFN widths alternate).
    gelu_bufs: RefCell<HashMap<usize, Option<Arc<Tensor<f32>>>>>,
    /// m=1 GEMV zero-pad buffers keyed (rows, pad_cols) (non-pow2 inter).
    gemv_pad_bufs: RefCell<HashMap<(usize, usize), Arc<Tensor<f32>>>>,
    /// Residual-add scratch keyed by element count.
    add_bufs: RefCell<HashMap<usize, Option<Arc<Tensor<f32>>>>>,
}

/// MLA (deepseek2) GPU state: the latent-attention plumbing the
/// Llama-shaped paths do not carry. Present iff `config.mla` -- every
/// other arch leaves this None and takes the existing paths unchanged.
struct MlaGpuState {
    /// Pool row width = next_pow2(cache_dim) (see
    /// CutileKvCache::effective_dims): the pow2 tile constraint of the
    /// paged flash attention. 576 -> 1024 on V2-Lite.
    kv_dim_pool: usize,
    /// C-tile granularity of the strided gather/scatter kernels (64: every
    /// MLA offset/width -- kv_lora 512, rope 64, nope 128, v_head 128,
    /// q_head_dim 192, h 2048 -- is a multiple).
    c_tile: usize,
    /// Private GEMM output buffers keyed by weight name, GROW-ONLY
    /// capacity (the 2026-12-01d OOM fix: the old (name, element-count)
    /// key allocated a NEW buffer for every distinct n_e the per-expert
    /// prefill path produced -- unbounded growth, ~1.5-2 GB/chunk, OOM'd
    /// the 8-chunk ppl at chunk 3).  KEYED BY NAME: the size-only key let
    /// every n=2048 GEMM (o_proj, shared down, expert downs) share ONE
    /// buffer -- an expert down clobbered the still-live shared-expert
    /// accumulator (the uncorrelated-but-right-norm MoE garbage on
    /// V2-Lite).  Same weight across layers reuses its buffer
    /// stream-ordered; callers receive an exact-size alias VIEW of the
    /// first `want` elements (the backing buffer may be larger).
    mla_out_bufs: RefCell<HashMap<String, Arc<Tensor<f32>>>>,
    /// Per-expert gate/up/down GEMM output rotation (prefill path): three
    /// grow-only cells shared across ALL experts -- the per-NAME pool
    /// above would still hold ~5k expert-named buffers (2+ GB steady
    /// state at 512-token chunks).  Liveness: gate (cell 0) and up (cell
    /// 1) are both consumed by the SiLU; the down (cell 0 again -- gate
    /// is dead by then) is consumed by the scatter-accumulate.
    moe_expert_bufs: RefCell<[Option<Arc<Tensor<f32>>>; 2]>,
    /// Latent (kv_a) RMSNorm: blocks = seq rows of kv_lora.
    latent_norm: RefCell<RmsnormScratch>,
    /// q_a RMSNorm (q_lora models; scratch reused as [seq, q_lora]).
    qa_norm: RefCell<RmsnormScratch>,
    /// q_attn staging [seq, n_heads, kv_dim_pool] (zero-padded absorbed q).
    q_attn_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Padded latent K rows [seq, kv_dim_pool] (also written as V).
    k_pad_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Gathered q_nope per head [seq, nope] (absorb GEMM input).
    q_nope_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Absorbed q per head [seq, kv_lora] (GEMM output staging).
    q_abs_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Gathered q_pe per head [seq, rope_dim].
    q_pe_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Gathered attention-output latent per head [seq, kv_lora].
    lat_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// v_b head output per head [seq, v_head].
    v_h_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Attention output [seq, n_heads * v_head] (o_proj input).
    attn_out_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// m=1 GEMV zero-pad buffers keyed (rows, pad_cols).
    gemv_pad_bufs: RefCell<HashMap<(usize, usize), Arc<Tensor<f32>>>>,
    /// Residual-add scratch keyed by element count.
    add_bufs: RefCell<HashMap<usize, Option<Arc<Tensor<f32>>>>>,
    /// SiLU-mul scratch keyed by width.
    silu_bufs: RefCell<HashMap<usize, Option<Arc<Tensor<f32>>>>>,
    /// MoE: gathered expert activation [max_rows, h_pad] (grown on demand).
    moe_x_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// MoE accumulator ping-pong pair [seq, h_pad].
    moe_acc: RefCell<[Option<Arc<Tensor<f32>>>; 2]>,
    /// MoE per-expert inverse index [-1; seq] (i32, uploaded per expert).
    moe_inv_buf: RefCell<Option<Arc<Tensor<i32>>>>,
    /// MoE per-expert weight row [seq] (f32, uploaded per expert).
    moe_w_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Device Norm-mode rope: cos/sin tables [seq, rope_dim/2], uploaded
    /// once per forward (keyed by the positions slice) and shared by all
    /// layers -- the exact MlaRope::cos_sin values, so the kernel output
    /// is bit-identical to the host reference.
    rope_cos: RefCell<Option<Arc<Tensor<f32>>>>,
    rope_sin: RefCell<Option<Arc<Tensor<f32>>>>,
    rope_pos_key: RefCell<Vec<u32>>,
    /// Rope outputs: k_pe [seq, rope_dim] and q_pe [seq, heads, rope_dim].
    rope_z_k: RefCell<Option<Arc<Tensor<f32>>>>,
    rope_z_q: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Batched-absorb k_b blobs (the [n_heads, kv_lora, nope] f32
    /// dequant, flat) keyed by the plain weight name -- the single-launch
    /// `cutile_mla_absorb` input (TEMPURA_NO_MLA_BATCH=1 bisects off).
    kb_blobs: RefCell<HashMap<String, Arc<Tensor<f32>>>>,
    /// Batched v_b blobs ([n_heads, v_head, kv_lora] f32 dequant, flat)
    /// -- the single-launch `cutile_mla_vproj` input.
    vb_blobs: RefCell<HashMap<String, Arc<Tensor<f32>>>>,
    /// Absorbed q staging [seq*n_heads, kv_lora] (batched arm).
    q_lat_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Split-width FA output staging [seq*n_heads, kv_lora] (batched arm).
    fa_out_buf: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Split-KV decode FA partials (flash-decoding): m/l sized
    /// splits*seq_pad*n_heads, acc that x kv_lora -- constant while the
    /// split count is fixed, so the buffers are reclaimed via cells.
    fa_m_parts: RefCell<Option<Arc<Tensor<f32>>>>,
    fa_l_parts: RefCell<Option<Arc<Tensor<f32>>>>,
    fa_acc_parts: RefCell<Option<Arc<Tensor<f32>>>>,
    /// The split count the partial buffers are sized for (0 = unset).
    fa_splits: Cell<usize>,
    /// Grouped-MoE decode scratch: Q8_1 activation keyed by k (elements;
    /// qs k/4 u32s, ds k/32 u32s), gate/up outputs [n_used*e_inter],
    /// slot-major down rows [n_used, h_pad].
    moe_x_qs: RefCell<HashMap<usize, Arc<Tensor<u32>>>>,
    moe_x_ds: RefCell<HashMap<usize, Arc<Tensor<u32>>>>,
    moe_g_out: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Device-side MoE routing (mla-fast4): the [n_used] selection
    /// tensors written by cutile_moe_route (persistent cells -- written
    /// every call before the downstream grouped kernels read them on the
    /// same stream) and the per-layer selection-bias upload (zeros when
    /// the model has no e_score_correction_bias / softmax gating).
    moe_sel_expert: RefCell<Option<Arc<Tensor<i32>>>>,
    moe_sel_weight: RefCell<Option<Arc<Tensor<f32>>>>,
    moe_route_bias: RefCell<HashMap<usize, Arc<Tensor<f32>>>>,
    moe_route_score: RefCell<Option<Arc<Tensor<f32>>>>,
    moe_route_mask: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Grouped Q6K down staging [n_used, e_inter_q6k] (zero-padded rows:
    /// the pad tail is zeroed at alloc and never written -- the weight
    /// K-pad contributes exact zeros).
    moe_down_x: RefCell<Option<Arc<Tensor<f32>>>>,
    moe_u_out: RefCell<Option<Arc<Tensor<f32>>>>,
    moe_slots: RefCell<Option<Arc<Tensor<f32>>>>,
}

pub struct CutileGpuModel {
    config: ModelConfig,
    /// Gemma-4 per-layer state (None for every other arch).
    g4: Option<G4State>,
    /// MLA (deepseek2) per-layer state (None for every other arch).
    mla: Option<MlaGpuState>,
    /// Design capacity (elements) of each decode scratch slot, set by
    /// preallocate_scratch -- the slot-heal path reallocates at this size
    /// (a per-weight n would shrink shared slots: Gemma-4's per-layer FFN
    /// widths alternate 6144/12288 through SLOT_GATE).
    slot_capacity: RefCell<[usize; NUM_SLOTS]>,
    /// Hybrid (attention + DeltaNet) model, v1 GPU support: the attention
    /// sublayers and all FFNs run on the device; each DeltaNet sublayer is
    /// bridged to the HOST (`deltanet_host::gdn_sublayer`, the validated CPU
    /// op sequence) with a D2H/H2D round-trip per layer per forward. The
    /// state update is small, which is what makes this viable; a GPU
    /// chunked/recurrent GDN kernel is the recorded follow-up.
    is_hybrid: bool,
    /// Mirrored `config.layer_kinds` for the layer loops (Some <=> hybrid).
    layer_kinds: Option<Vec<crate::config::LayerKind>>,
    /// prism.hadamard runtime (Bonsai 2 folded weights): the device-side
    /// signs+FWHT transform (`cutile_hadamard`) applied before every folded
    /// matmul in `gemm_any_d2d_slot` / `lm_head_gemm`, bit-equal to the CPU
    /// `HadamardRuntime::prepare`.
    hadamard: Option<crate::hadamard::HadamardRuntime>,
    hd: RefCell<tempura_kernels::cutile_hadamard::CutileHadamard>,
    /// Cached per-width sign tensors for `hd` (uploaded once per width).
    hd_signs: RefCell<HashMap<(usize, usize), Arc<Tensor<f32>>>>,
    /// DeltaNet state for the host bridge (v1: single-sequence, reset on
    /// position == 0 together with the KV cache).
    dn_state: RefCell<Option<crate::deltanet_state::DeltaNetState>>,
    /// GPU GDN path (gdn-kernel round): launcher + per-layer device state
    /// (recurrence state, conv-history ping-pong) + uploaded small tensors.
    /// None when the model is not hybrid or the GDN weight set failed to
    /// upload (the host bridge covers it). TEMPURA_NO_GDN_GPU=1 bisects.
    gdn: RefCell<Option<GdnGpuState>>,
    /// [m, dn_pad] pad buffers for the out_proj operand (dn_dim -> dn_pad).
    gdn_pad_scratch: RefCell<HashMap<usize, Arc<Tensor<f32>>>>,
    /// GPU ATTENTION path for hybrids (2026-11-30e): per-layer fused-q
    /// geometry + the rope/QK-norm/gate scratches. None when the attention
    /// weight set failed to upload -- the host bridge covers.
    /// TEMPURA_NO_ATTN_GPU=1 bisects.
    hybrid_attn: RefCell<Option<HybridAttnState>>,
    /// next_pow2(hidden_size.div_ceil(BK) * BK) -- padded column count for h-wide activations.
    h_pad: usize,
    /// next_pow2(q_dim.div_ceil(BK) * BK) -- padded column count for attention output (o_proj).
    q_pad: usize,
    /// next_pow2(intermediate_size.div_ceil(BK) * BK) -- padded column count for FFN activations.
    inter_pad: usize,
    device_weights: HashMap<String, DeviceWeight>,
    /// Q4_K-quantized projection weights stored in packed GPU format.
    device_weights_q4k: HashMap<String, DeviceWeightQ4K>,
    /// Q2_0-quantized projection weights stored in packed GPU format.
    device_weights_q2: HashMap<String, DeviceWeightQ2>,
    /// Q6_K-quantized projection weights stored in packed GPU format.
    device_weights_q6k: HashMap<String, DeviceWeightQ6K>,
    /// MXFP4-quantized projection weights (E2M1 packed + UE8M0 block scales).
    /// Populated when original BF16/F16 safetensors weights are available.
    device_weights_mxfp4: HashMap<String, DeviceWeightMxfp4>,
    /// MXFP4-quantized weights in tiled kernel layout for mxf4_batch_gemm_tiled.
    /// Populated at model load time by dequanting Q4K weights to f32, then to MXFP4 tiled format.
    device_weights_mxfp4_tiled: HashMap<String, DeviceWeightMxfp4Tiled>,
    /// MXFP4 tiled batch GEMM dispatcher (sm_120a only, None on other hardware).
    mxfp4_gemm: Option<MxfpGemm>,
    /// Pre-allocated device buffer for MXFP4 activation packed nibbles (batch decode).
    /// Sized for [max_batch_graph * h_pad / 2] u8. Reused across layers.
    mxfp4_act_packed: Option<Arc<Tensor<u8>>>,
    /// Pre-allocated device buffer for MXFP4 activation tile scales (batch decode).
    /// Sized for [(max_batch_graph/16) * (h_pad/32)] u8.
    mxfp4_act_scales: Option<Arc<Tensor<u8>>>,
    /// Pre-allocated device buffer for MXFP4 output buffers (batch decode, inter-width).
    /// Sized for [max_batch_graph * inter] f32. Reused for gate/up/down projections.
    mxfp4_out_inter: Option<Arc<Tensor<f32>>>,
    /// Pre-allocated device buffer for MXFP4 output (h-width projections: Q, K, V, O, final).
    mxfp4_out_h: Option<Arc<Tensor<f32>>>,
    /// Pre-uploaded RMSNorm weight vectors (1-D, `[h_pad]` elements) keyed by
    /// their HuggingFace tensor name (e.g. `model.layers.0.input_layernorm.weight`).
    norm_weights: HashMap<String, Arc<Tensor<f32>>>,
    /// Pre-uploaded attention Q/K/V bias vectors (1-D, `[q_dim]`/`[kv_dim]`)
    /// keyed by HF name (e.g. `model.layers.0.self_attn.q_proj.bias`) --
    /// Qwen2/Phi-family. Applied via cutile_bias_add_rows after the
    /// projections, BEFORE rope (the bias is part of the projection).
    qkv_biases: HashMap<String, Arc<Tensor<f32>>>,
    matmul: CutileMatMul,
    /// Q4_K on-GPU GEMV dispatcher -- shares the same CUDA stream as `matmul`.
    q4k_gemv: CutileQ4Gemv,
    /// Q2_0 on-GPU GEMV dispatcher -- shares the same CUDA stream as `matmul`.
    q2_gemv: CutileQ2Gemv,
    /// Hand-optimized oxide Q2_0 GEMV kernel (replaces cuTile for M=1 decode).
    ///
    /// `None` when the `oxide-gemv` feature was not compiled in or when the
    /// oxide build step failed; falls back to `q2_gemv` (cuTile) in that case.
    oxide_q2_gemv: Option<OxideQ2Gemv>,
    /// Oxide decode flash-attention kernel -- accepts kv_len as device pointer,
    /// enabling single-capture CUDA graph without stale kv_len.
    oxide_decode_attn: Option<OxideDecodeAttn>,
    /// GPU greedy argmax (decode fast path): None on non-sm_120 or load
    /// failure -- forward_greedy then returns None and callers fall back to
    /// the full logits download + CPU argmax.
    greedy_argmax: Option<tempura_kernels::greedy_argmax::GreedyArgmax>,
    /// 2-element u32 (one packed u64) output buffer for the argmax kernel.
    /// Stable address; re-zeroed via cuMemsetD32Async before each launch.
    greedy_out: Option<Arc<Tensor<u32>>>,
    /// Stable-address device scratch for the split-K decode attention
    /// (`OxideDecodeAttn::splitk_scratch_len` f32 elements). Allocated before
    /// any CUDA graph capture so the baked-in pointer stays valid for every
    /// replay of the graph's lifetime. `None` when the split-K pair is absent
    /// from the PTX (falls back to kpar) or allocation failed.
    attn_splitk_scratch: Option<Arc<Tensor<f32>>>,
    /// TEMPURA_DEBUG_NAN=1: run decode steps WITHOUT CUDA graph capture and
    /// D2H-check every intermediate tensor, eprinting the first op that
    /// produces NaN (numerical bisection of the decode pipeline).
    debug_nan_trace: bool,
    /// Hand-optimized oxide Q4_K GEMV kernel (replaces cuTile for M=1 decode).
    oxide_q4k_gemv: Option<OxideQ4kGemv>,
    /// Hand-optimized oxide Q6_K GEMV kernel (replaces cuTile for M=1 decode).
    oxide_q6k_gemv: Option<OxideQ6kGemv>,
    /// Q6_K on-GPU GEMV dispatcher -- shares the same CUDA stream as `matmul`.
    q6k_gemv: CutileQ6kGemv,
    flash_attn: CutileFlashAttention,
    cutile_rmsnorm: CutileRmsNorm,
    cutile_rope: CutileRoPE,
    cutile_elementwise: CutileElementwise,
    /// Scatter-write kernel for KV cache updates inside the CUDA graph.
    ///
    /// Reads `d_kv_write_offset` from device at execution time, eliminating
    /// 64 `cuGraphExecMemcpyNodeSetParams` calls per decode step.
    kv_scatter_write: KvScatterWrite,
    /// Pre-allocated decode output scratch buffers indexed by SLOT_* constants.
    ///
    /// Eliminates the `api::zeros` allocation inside `forward_bt_device_to_device`
    /// for the 7 projection GEMMs + lm_head per decode token (m=1 only).
    /// Single-threaded inference guarantees each slot's Arc has strong_count == 1
    /// when the next layer begins, so `Arc::try_unwrap` can reclaim the Tensor
    /// without re-allocating device memory.
    scratch: RefCell<[Option<Arc<Tensor<f32>>>; NUM_SLOTS]>,
    /// EAGLE-3 speculative head (None until `eagle_upload` -- see eagle.rs).
    /// Taps are written by the decode/prefill paths ONLY when this is Some.
    eagle: Option<EagleGpuState>,
    /// Pre-allocated RoPE scratch for Q (sized for min(max_seq_len, 4096) x n_heads).
    q_rope_scratch: RefCell<RopeScratch>,
    /// Pre-allocated RoPE scratch for K (sized for min(max_seq_len, 4096) x n_kv_heads).
    k_rope_scratch: RefCell<RopeScratch>,
    /// Prefill-only RoPE scratch for Q.  Separate from `q_rope_scratch`
    /// because prefill grows these via `ensure_capacity` (chunk-sized num_sh),
    /// which reallocates -- the decode/graph scratches must keep their
    /// pointer-baked buffers stable.  Also hosts the cos/sin cache that makes
    /// layers 2..N of a chunk upload-free.
    prefill_q_rope_scratch: RefCell<RopeScratch>,
    /// Prefill-only RoPE scratch for K (see `prefill_q_rope_scratch`).
    prefill_k_rope_scratch: RefCell<RopeScratch>,
    /// Pre-allocated RMSNorm scratch for pre-attention norm (seq_len=1 / decode).
    pre_attn_norm_scratch: RefCell<RmsnormScratch>,
    /// Gemma-2 output norms (attn / FFN output before the residual adds).
    /// Dedicated scratches: the shared norm scratches' outputs are still
    /// Arc-referenced at the post-norm points, and a fallback allocation
    /// inside CUDA graph capture is illegal (DriverError 900).
    attn_post_norm_scratch: RefCell<RmsnormScratch>,
    ffn_post_norm_scratch: RefCell<RmsnormScratch>,
    /// Prefill-chunk-sized variants (the decode-sized buffers above must
    /// never be resized mid-run -- a grow inside CUDA graph capture is
    /// DriverError 900; same contract as prefill_pre/post_attn_norm_scratch).
    prefill_attn_post_norm_scratch: RefCell<RmsnormScratch>,
    prefill_ffn_post_norm_scratch: RefCell<RmsnormScratch>,
    /// Pre-allocated RMSNorm scratch for post-attention norm (seq_len=1 / decode).
    post_attn_norm_scratch: RefCell<RmsnormScratch>,
    /// Pre-allocated output buffer for the post-attention residual add (seq_len=1).
    ///
    /// Eliminates the `api::zeros.sync_on` allocation inside `add_device` for
    /// the 28 residual adds per decode token after the attention output.
    post_attn_add_scratch: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Pre-allocated output buffer for the post-FFN residual add (seq_len=1).
    ffn_add_scratch: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Pre-allocated output buffer for `decode_attention_device_scratch` (seq_len=1).
    ///
    /// Eliminates the `api::zeros.sync_on` (= full stream sync + alloc) inside
    /// `decode_attention_device` -- 28 blocked allocs per decode token become zero.
    attn_out_scratch: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Padded attn-out buffers [m, q_pad] keyed by m (decode: m=1, prefill:
    /// m=seq_len, batch: m=batch). The pad region beyond q_dim stays zero
    /// forever (only valid prefixes are D2D-copied in). Allocated lazily on
    /// the eager first call and PRE-ALLOCATED at the capture sites --
    /// cudaMallocAsync during stream capture is DriverError 900 (found via
    /// Qwen2.5-7B, whose q_dim 3584 pads to 4096; Llama/Mistral's 4096
    /// q_dim needs no padding and never hit this, 2026-11-07).
    attn_pad_scratch: RefCell<std::collections::HashMap<usize, Arc<Tensor<f32>>>>,
    /// [m_pad, k] compact activation buffers for the MXFP4 prefill GEMM on
    /// h != h_pad models (Qwen2.5: rmsnorm emits h_pad=4096-strided rows,
    /// weights are native k=3584 -- the GEMM needs contiguous k). Keyed by
    /// (m_pad, k); grow-once per chunk shape.
    mxfp4_compact_scratch:
        RefCell<std::collections::HashMap<(usize, usize), Arc<Tensor<f32>>>>,
    /// [m, h_pad] pad buffers for the decode path's o_proj / down_proj
    /// residual-add operands (h != h_pad models, e.g. Qwen2.5 h=3584 ->
    /// h_pad=4096). Two separate maps: the add kernels read both buffers
    /// asynchronously, so o and down cannot share one.
    oproj_pad_scratch: RefCell<std::collections::HashMap<usize, Arc<Tensor<f32>>>>,
    down_pad_scratch: RefCell<std::collections::HashMap<usize, Arc<Tensor<f32>>>>,
    /// Hybrid-path (forward_hybrid) scratch for the DEVICE-RESIDENT residual
    /// stream: h->h_pad pad buffers for the sublayer/FFN-down outputs (the
    /// compact [m, h] rows the gemms emit) + the residual-add pool.  Separate
    /// maps from down_pad_scratch: that one holds [m, inter_pad] silu pads
    /// keyed by the same m -- sharing would alias two different row widths.
    hybrid_h_pad_scratch: RefCell<std::collections::HashMap<usize, Arc<Tensor<f32>>>>,
    hybrid_resid_add_scratch: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Pooled buffers for on-device prefill attention (`prefill_attention_device`):
    /// head-major Q/K/V gathers, flash output, interleaved output.  Grown on
    /// demand per (seq_pad, kv_pad); zero steady-state allocs per layer.
    prefill_attn_scratch: RefCell<PrefillAttnScratch>,
    /// Pre-allocated output buffer for `silu_mul_device_scratch` (seq_len=1).
    ///
    /// Same motivation as `attn_out_scratch`: eliminates 28 sync-on allocs per token.
    silu_out_scratch: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Prefill-only scratch pools (norms / residual adds / SiLU) -- the decode
    /// pools are sized for seq_len=1 and, for the graph path, pointer-baked;
    /// prefill reuses the same *_scratch methods with these dedicated pools,
    /// whose buffers grow on the first size-mismatched call.  Eliminates the
    /// ~288 blocking api::zeros.sync_on allocs a 32-layer 128-token chunk used
    /// to issue (3 per RMSNorm x2, 1 per residual add x2, 1 per SiLU).
    prefill_pre_attn_norm_scratch: RefCell<RmsnormScratch>,
    prefill_post_attn_norm_scratch: RefCell<RmsnormScratch>,
    prefill_post_attn_add_scratch: RefCell<Option<Arc<Tensor<f32>>>>,
    prefill_ffn_add_scratch: RefCell<Option<Arc<Tensor<f32>>>>,
    prefill_silu_scratch: RefCell<Option<Arc<Tensor<f32>>>>,

    /// Pre-allocated zero-padded scratch for down-projection input when inter_pad != inter.
    ///
    /// For models with non-power-of-2 intermediate sizes (e.g. Llama-3.1-8B inter=14336,
    /// inter_pad=16384), the SiLU output needs to be padded from `inter` to `inter_pad`
    /// before the down projection matmul.  Without this, the path does a D->H download +
    /// H->D re-upload (with a stream sync) every layer -- 32 stalls per decode token.
    ///
    /// This scratch holds `inter_pad` f32 elements.  Positions `0..inter` are overwritten
    /// by a GPU-side D->D copy from the SiLU output each layer; positions `inter..inter_pad`
    /// remain zero from the initial allocation (never written after init).
    down_proj_pad_scratch: RefCell<Option<Arc<Tensor<f32>>>>,

    /// Prefill (m>1) GEMM output buffers indexed by SLOT_* constants.
    ///
    /// The decode `scratch` pool is sized for m=1 and its tensors are handed
    /// to CUDA-graph-captured decode paths, so prefill keeps a separate pool:
    /// grown on demand to `[m_pad * n]` for the largest chunk seen, reused
    /// across layers (single-stream ordering makes overwrite-after-consume
    /// safe). Never referenced by any captured graph -- prefill runs eager.
    prefill_scratch: RefCell<[Option<Arc<Tensor<f32>>>; NUM_SLOTS]>,
    /// MXFP4 activation buffers for prefill, grown on demand to the largest
    /// `[m_pad, k]` seen. Kept separate from `mxfp4_act_packed`/`_scales`
    /// because those are pointer-baked into the captured batch-decode graph
    /// and must never be reallocated.
    prefill_mxfp4_packed: RefCell<Option<Arc<Tensor<u8>>>>,
    prefill_mxfp4_scales: RefCell<Option<Arc<Tensor<u8>>>>,

    // -- CUDA graph capture fields ---------------------------------------------
    //
    // For decode (seq_len=1) the forward pass is captured into a CUDA graph on
    // the first step and replayed on subsequent steps.  Before each replay the
    // baked-in per-step kernel parameters (position, kv_len, KV write offset)
    // are refreshed via `cuGraphExecUpdate_v2`, which re-captures a lightweight
    // template on the same stream and patches the exec in-place -- one driver call
    // instead of ~200 individual `cuLaunchKernel` submissions.
    /// Pre-allocated device buffer that holds the embedding of the current decode
    /// token.  The CPU computes the embedding, copies it here with
    /// `cuda_core::memcpy_htod_async` BEFORE `cuStreamBeginCapture`, so the graph
    /// reads the latest value on every replay.
    d_embed: Arc<Tensor<f32>>,

    // -- Device-side decode scalars for single-capture CUDA graph (Opt 5) ------
    //
    // Written H->D before each graph replay so the graph can be captured once
    // and replayed N times without cuStreamBeginCapture per token.
    /// kv_len after the current step's KV append (f32 for cuTile compatibility; read by flash attention).
    d_kv_len: Arc<Tensor<f32>>,
    /// Host-side staging for the per-request `d_kv_len` H2D in the batch
    /// attention fallback.  Model-owned so the async copy's source outlives
    /// the launch (the pre-c94572d stack local could be overwritten before
    /// an async copy read it).
    kv_len_stage: std::cell::RefCell<Vec<f32>>,
    /// Scratch pool for the no-graph ragged batch decode path (see
    /// [`NoGraphBatchScratch`]).
    nograph: RefCell<NoGraphBatchScratch>,
    /// Current token position for RoPE (f32 for cuTile compatibility).
    d_positions: Arc<Tensor<f32>>,
    /// KV cache write slot before the current step's append (raw i32, not a cuTile tensor).
    d_kv_write_offset: Arc<Tensor<i32>>,

    // -- CUDA-graph-stable RoPE rows --------------------------------------------
    //
    // cutile_rope_from_table takes `pos` as a host launch scalar, which a CUDA
    // graph bakes at capture time and replays STALE (every decoded token after
    // the first rotated at the capture position). Instead of patching graph
    // nodes, the captured graph gathers the current cos/sin table row into
    // these one-row buffers with `d2d_gather_row`, which reads the position
    // from `d_positions` at EXECUTION time (same pattern as the KV write
    // offset). The rope kernel then runs with pos=0 against the row buffers.
    /// Current cos table row `[head_dim/2]`, refreshed in-graph per step.
    d_rope_cos_row: Arc<Tensor<f32>>,
    /// Current sin table row `[head_dim/2]`, refreshed in-graph per step.
    d_rope_sin_row: Arc<Tensor<f32>>,

    /// Pre-allocated RMSNorm scratch for the final model norm applied after the
    /// layer loop (seq_len=1 decode only).  Eliminates the three `api::zeros`
    /// allocations inside `forward_device_fused` that would otherwise block
    /// CUDA graph capture.
    final_norm_scratch: RefCell<RmsnormScratch>,

    /// Cached CUDA graph executable for the decode forward pass.
    ///
    /// `None` until the first decode step.  On each decode step the graph is
    /// re-captured (template) and the exec is updated via `cuGraphExecUpdate_v2`,
    /// allowing per-step parameters (pos, kv_len, KV cache write offset) to vary
    /// while the graph topology stays fixed.
    cached_decode_graph: RefCell<Option<DecodeGraph>>,
    /// Per-RUN decode graphs for the serving m=1 route (PooledM1 mode).
    /// Keyed by (layer-0 K run base pointer, pool dtype tag): a pooled
    /// graph is a "decode step on the run at base X in dtype D" template
    /// -- session-agnostic (all per-step scalars are device-read), so
    /// runs reused at the same base share the graph legitimately.
    /// Validated against the current run base pointers on every call; a
    /// realloc/swap that moves the run re-captures.  Deliberately NOT
    /// keyed on capacity_gen: nothing in this graph depends on capacity
    /// (kv_len / write offset / position are device-read, the kpar
    /// attention grid is fixed), so extend-in-place growth replays fine.
    /// Capped: cleared wholesale when it exceeds 32 entries (freed runs
    /// leave stale entries behind; re-capture is cheap and rare).
    pooled_decode_graphs: RefCell<HashMap<(u64, u8), DecodeGraph>>,
    /// CUDA graph for the prefill chunk's layer loop (captured on 2nd call
    /// with the same key, replayed on 3rd+). None when not yet captured.
    cached_prefill_graph: RefCell<Option<PrefillGraph>>,
    /// The key of the LAST prefill forward -- used to detect the 2nd call
    /// (the first call runs eagerly to allocate all buffers; the second
    /// captures).
    prefill_last_key: RefCell<Option<(usize, Vec<u32>)>>,
    /// Pre-allocated last-row buffer for the prefill final norm (the old
    /// path allocated it per call with api::zeros.sync_on -- illegal during
    /// graph capture). Stable address; the D->D row copy writes into it.
    prefill_last_row: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Shared-quantize group flag: set by the prefill layer loop around the
    /// q/k/v and gate/up projection groups (same input activation), so the
    /// Q8_1 quantize inside the mmq GEMM wrappers can be computed ONCE per
    /// group and reused by the sibling projections. Off everywhere else --
    /// no other call site can consult the cache.
    quant_share_active: Cell<bool>,
    /// Generation counter, bumped at every group boundary. An entry is a
    /// cache HIT only within the group that quantized it -- the norm
    /// scratch buffers are reused across layers/chunks, so pointer-keyed
    /// entries must not survive past their group.
    quant_share_gen: Cell<u64>,
    /// Per-key Q8_1 snapshot buffers for the shared-quantize groups, keyed
    /// (activation device ptr, row-window offset, k). Each key owns
    /// DEDICATED buffers (2026-11-28 bug fix: the first version replayed
    /// the shared pooled x_qs/x_ds, which a multi-window projection
    /// (m > 128) overwrites before the siblings replay their earlier
    /// windows -- corruption that grew with window count; pp128 was
    /// byte-identical, MMLU/ppl were not). Buffers are reused across
    /// groups keyed by (ptr, row, k): stream-ordered safe (single stream,
    /// program order), re-quantized whenever the generation mismatches.
    quant_share_cache: RefCell<HashMap<(usize, usize, usize), QuantShareEntry>>,

    // -- Multi-stream QKV concurrency ------------------------------------------
    //
    // K [kv_dim x h] and V [kv_dim x h] are independent of Q [q_dim x h] and
    // can execute concurrently: for GQA models K and V are 4x smaller and hide
    // behind Q's latency.  During CUDA graph capture in RELAXED mode, operations
    // on `stream_kv` that wait on `event_fork` (recorded on `stream_main`) are
    // automatically included in the graph as concurrent nodes.
    /// Secondary CUDA stream for concurrent K and V GEMVs in decode graph.
    stream_kv: Arc<cuda_core::Stream>,
    /// Fork event: recorded on stream_main after normed_dev is ready; waited on
    /// by stream_kv to join the capture graph and establish the dependency edge.
    event_fork: cuda_core::Event,
    /// Join event: recorded on stream_kv after V GEMV; waited on by stream_main
    /// before RoPE to ensure K and V results are visible on the main timeline.
    event_kv_done: cuda_core::Event,

    // -- Batch decode CUDA graph (M > 1 simultaneous sequences) ---------------
    //
    // Pre-allocated device buffers sized for MAX_BATCH_GRAPH sequences.
    // Written H->D before each graph replay; the graph reads from stable
    // device pointers -- topology-stable across steps.
    //
    // Requirements for capture:
    //   (a) All Q4K weights -> sm120 batch kernel (no dynamic allocation).
    //   (b) All M sequences synchronized (same position, same kv_len).
    //   (c) q_pad == q_dim (no attn-output padding needed; true for all standard
    //       LLaMA/Qwen models where n_heads * head_dim is already a power-of-2).
    /// Maximum number of sequences the batch graph is sized for.
    max_batch_graph: usize,

    /// One [h_pad] embedding buffer per sequence (H->D written before graph launch).
    d_embed_batch: Vec<Arc<Tensor<f32>>>,

    /// Working hidden state [max_batch_graph x h_pad] used throughout the layer loop.
    /// Initialised from the M embeddings (D->D concat) before graph launch.
    batch_hidden: Arc<Tensor<f32>>,

    /// Pre-attention normed hidden [max_batch_graph x h_pad].
    batch_normed1: Arc<Tensor<f32>>,
    /// Post-attention normed hidden [max_batch_graph x h_pad].
    batch_normed2: Arc<Tensor<f32>>,

    /// Batch GEMV outputs -- pre-allocated to avoid allocation inside graph capture.
    batch_gemv_q: Arc<Tensor<f32>>, // [max_batch_graph x q_dim]
    batch_gemv_k: Arc<Tensor<f32>>,    // [max_batch_graph x kv_dim]
    batch_gemv_v: Arc<Tensor<f32>>,    // [max_batch_graph x kv_dim]
    batch_gemv_gate: Arc<Tensor<f32>>, // [max_batch_graph x inter]
    batch_gemv_up: Arc<Tensor<f32>>,   // [max_batch_graph x inter]
    batch_gemv_o: Arc<Tensor<f32>>,    // [max_batch_graph x h_pad] (O-proj output)
    batch_gemv_down: Arc<Tensor<f32>>, // [max_batch_graph x h_pad] (down-proj output)

    /// Per-sequence Q slices for RoPE [max_batch_graph][q_dim].
    batch_q_seqs: Vec<Arc<Tensor<f32>>>,
    /// Per-sequence K slices for RoPE [max_batch_graph][kv_dim].
    batch_k_seqs: Vec<Arc<Tensor<f32>>>,
    /// Per-sequence V slices (stable device ptrs for KV scatter-write) [max_batch_graph][kv_dim].
    batch_v_seqs: Vec<Arc<Tensor<f32>>>,

    /// Stable K-after-RoPE output per sequence [max_batch_graph][kv_dim].
    /// D->D copied from RoPE output each layer so the KV scatter-write kernel
    /// reads from a known, fixed device address baked in at graph capture.
    batch_k_rot: Vec<Arc<Tensor<f32>>>,
    /// Stable Q-after-RoPE output per sequence [max_batch_graph][q_pad].
    batch_q_rot: Vec<Arc<Tensor<f32>>>,

    /// Per-sequence attention output [max_batch_graph][q_dim].
    batch_attn_out: Vec<Arc<Tensor<f32>>>,

    /// Concatenated O-proj input [max_batch_graph x q_pad] (= batch_attn_out for q_pad==q_dim).
    batch_oproj_in: Arc<Tensor<f32>>,

    /// Scratch for batch residual adds.
    batch_post_attn_add_scratch: RefCell<Option<Arc<Tensor<f32>>>>,
    batch_ffn_add_scratch: RefCell<Option<Arc<Tensor<f32>>>>,

    /// SiLU-gated multiply scratch [max_batch_graph x inter].
    batch_silu_out_scratch: RefCell<Option<Arc<Tensor<f32>>>>,

    /// Compact down-proj input [max_batch_graph x inter] (used when inter_pad != inter).
    batch_down_compact: Option<Arc<Tensor<f32>>>,

    /// RMSNorm scratch for batch pre-attn / post-attn / final norm.
    batch_pre_attn_norm_scratch: RefCell<RmsnormScratch>,
    batch_post_attn_norm_scratch: RefCell<RmsnormScratch>,
    batch_final_norm_scratch: RefCell<RmsnormScratch>,

    /// Q8_1 quantisation scratch for h-width Q4K projections (Q, K, V, O, gate, up).
    /// Sized [max_batch_graph x h_pad / 4] (qs) and [max_batch_graph x h_q8_blocks] (ds).
    batch_q8_qs_h: Arc<Tensor<u32>>,
    batch_q8_ds_h: Arc<Tensor<u32>>,

    /// Q8_1 quantisation scratch for inter-width Q4K projection (down).
    /// Sized [max_batch_graph x inter / 4] (qs) and [max_batch_graph x inter_q8_blocks] (ds).
    batch_q8_qs_i: Arc<Tensor<u32>>,
    batch_q8_ds_i: Arc<Tensor<u32>>,

    /// Per-sequence silu-output row buffers [max_batch_graph][inter].
    /// Used as pre-allocated temporaries when down_proj is Q6K (Q4_K_M models),
    /// so that the sequential Q6K GEMV calls can be captured in the CUDA graph.
    batch_silu_row_bufs: Vec<Arc<Tensor<f32>>>,

    /// Device pointer arrays [max_batch_graph x u64] for batch KV scatter-write.
    /// Stored as raw CUdeviceptr (cuMemAlloc'd) because cuTile Tensor<u64> is
    /// not a supported type.  The memory holds `max_batch_graph x 8` bytes.
    /// Repurposed as K/V cache base pointer arrays for oxide_decode_attn_batch.
    batch_src_k_ptrs_dev: cuda_core::sys::CUdeviceptr,
    batch_src_v_ptrs_dev: cuda_core::sys::CUdeviceptr,

    /// Per-sequence kv_len device array [max_batch_graph x i32].
    /// Updated H->D before each batch graph replay with current seq_len+1 values.
    batch_attn_kv_lens_dev: cuda_core::sys::CUdeviceptr,

    /// Per-layer K/V cache base pointers [MAX_ATTN_LAYERS x max_batch_graph x u64].
    /// Filled once before graph capture (stable KV cache addresses); never updated
    /// inside the CUDA graph itself.
    batch_attn_all_k_ptrs: cuda_core::sys::CUdeviceptr,
    batch_attn_all_v_ptrs: cuda_core::sys::CUdeviceptr,

    /// Cached batch CUDA graph executable (dp4a path).
    cached_batch_graph: RefCell<Option<BatchDecodeGraph>>,

    /// Cached MXFP4 batch CUDA graph executable.
    /// Separate from cached_batch_graph so both dp4a and MXFP4 graphs can coexist.
    /// Captured with forward_batch_mxfp4_inner_graph (MXFP4 unconditional).
    cached_mxfp4_batch_graph: RefCell<Option<BatchDecodeGraph>>,

    /// Ragged (position-synced) batch CUDA graphs for `m >= 2` serving
    /// steps on f16/e4m3 pools, keyed `(m, dtype_tag)`.  All per-step
    /// scalars (per-row positions, per-row KV write offsets, per-row
    /// kv_lens, per-layer run base pointers) are read from device arrays
    /// uploaded H->D before each replay, so a graph is
    /// batch-COMPOSITION-independent: any m sessions sharing the pool
    /// dtype replay the same graph -- no re-capture on session churn and
    /// no run-pointer validation (the base arrays are refreshed per step).
    /// TEMPURA_NO_M2P_GRAPH=1 bisects the route off.
    ragged_batch_graphs: RefCell<std::collections::HashMap<(usize, u8), BatchDecodeGraph>>,

    /// Lazily-allocated device arrays + host staging for the ragged graph
    /// route (see `RaggedGraphState`).  None until the first eligible
    /// m >= 2 step.
    ragged_graph_state: RefCell<Option<RaggedGraphState>>,

    /// True when every projection weight in every layer is Q4K -- a precondition
    /// for the batch CUDA graph path (which only handles Q4K projections).
    all_proj_q4k: bool,
}

/// RAII wrapper for the batch-decode CUDA graph executable.
struct BatchDecodeGraph {
    cu_exec: cuda_core::sys::CUgraphExec,
    cu_graph: cuda_core::sys::CUgraph,
    device: Arc<cuda_core::Device>,
    m: usize,
    /// KV-cache device pointers captured at graph instantiation time [layer][seq].
    /// Checked on every replay: if any pointer changes (fresh-per-call bench pattern),
    /// the graph is invalidated and re-captured on the next call.
    captured_k_ptrs: Vec<Vec<u64>>,
    captured_v_ptrs: Vec<Vec<u64>>,
    /// Per-seq KV capacity generations at capture time (p20 4b-3):
    /// pooled runs GROW in place -- same pointers, bigger run -- which
    /// outgrows the scratch/grid baked at capture.  Pointer validation
    /// cannot see it; the generation can.
    captured_capacity_gens: Vec<usize>,
}

impl Drop for BatchDecodeGraph {
    fn drop(&mut self) {
        let _ = self.device.primary_context().and_then(|c| c.bind_to_thread());
        if !self.cu_exec.is_null() {
            let _ = unsafe { cuda_core::sys::cuGraphExecDestroy(self.cu_exec) };
        }
        if !self.cu_graph.is_null() {
            let _ = unsafe { cuda_core::sys::cuGraphDestroy(self.cu_graph) };
        }
    }
}

unsafe impl Send for BatchDecodeGraph {}
unsafe impl Sync for BatchDecodeGraph {}

// SAFETY: CutileMatMul, CutileFlashAttention and Tensor<f32> hold raw CUDA pointers,
// but tempura uses a single-threaded inference path per model instance.
unsafe impl Send for CutileGpuModel {}
unsafe impl Sync for CutileGpuModel {}

/// Per-layer GPU GDN geometry + device state (the gdn-kernel round).
///
/// GPU state for the hybrid (qwen35/Bonsai) ATTENTION sublayers: per-layer
/// fused-q geometry and the rope / QK-norm / gate scratches. The weights
/// upload through the standard GEMM maps (f32-dequant, hadamard-fold hooks
/// included); this holds everything else.
struct HybridAttnState {
    /// Per attention layer: the q_proj output width (2*q_dim when the
    /// Q+sigmoid-gate projection is fused, q_dim otherwise).
    q_cols: Vec<usize>,
    /// Partial-rope scratches (dedicated per tensor class: the partial
    /// tables are rope_half-wide, never share with a full-width caller).
    rope_q: RefCell<RopeScratch>,
    rope_k: RefCell<RopeScratch>,
    /// Per-head Q/K RMSNorm (head_dim-wide rows).
    qnorm: RefCell<RmsnormScratch>,
    knorm: RefCell<RmsnormScratch>,
    /// Fused-q split outputs (pooled).
    qgate_q: RefCell<Option<Arc<Tensor<f32>>>>,
    qgate_g: RefCell<Option<Arc<Tensor<f32>>>>,
    /// Zero q bias for layers without one (the split kernel always adds
    /// a bias tile).
    q_bias_zeros: Arc<Tensor<f32>>,
    /// Sigmoid-gated attention output (pooled).
    sigmoid_out: RefCell<Option<Arc<Tensor<f32>>>>,
}

/// The projections run through the standard GEMM machinery (f32-dequant
/// uploads under the HF names); this holds everything else: the
/// `CutileDeltaNet` launcher, per-layer recurrence state and conv-history
/// ping-pong pair, and the small tensors (transposed conv1d weight, bias,
/// ssm.norm, A_log, dt bias).
struct GdnGpuState {
    dn: tempura_kernels::cutile_deltanet::CutileDeltaNet,
    /// Per DeltaNet layer: geometry derived at upload (mirror of
    /// deltanet_host's shape logic).
    geom: Vec<GdnLayerGeom>,
    /// Per DeltaNet layer: recurrence state [heads*hd*hd] (Option for the
    /// take/put discipline -- the launcher consumes and returns it).
    state: Vec<Option<Tensor<f32>>>,
    /// Per DeltaNet layer: conv history ping-pong pair ([(K-1)*conv_dim]).
    hist: Vec<[Option<Tensor<f32>>; 2]>,
    hist_cur: Vec<usize>,
    state_n: usize,
    /// GDN v-head permutation geometry (tiled -> grouped, the host
    /// bridge's perm_gdn_v): (nk, rep); (heads, 1) = identity.
    v_perm: (usize, usize),
    /// Per-layer history sizes (conv_dim differs between the qkv and
    /// in_proj weight forms).
    hist_n: Vec<usize>,
    small: HashMap<String, Arc<Tensor<f32>>>,
}

#[derive(Clone)]
struct GdnLayerGeom {
    has_in_proj: bool,
    has_ba: bool,
    qkv_cols: usize,
    key_dim: usize,
    conv_dim: usize,
    kernel_size: usize,
}

impl GdnGpuState {
    /// Zero the recurrence states + conv histories (new session --
    /// position == 0, the same reset point as the KV cache).
    fn reset(&mut self, stream: &Arc<Stream>) {
        let zeros = |n: usize| -> Tensor<f32> {
            api::zeros::<f32>(&[n])
                .sync_on(stream)
                .expect("gdn reset: zeros alloc")
        };
        for s in &mut self.state {
            *s = Some(zeros(self.state_n));
        }
        for (hh, n) in self.hist.iter_mut().zip(self.hist_n.iter()) {
            *hh = [Some(zeros(*n)), Some(zeros(*n))];
        }
        for c in &mut self.hist_cur {
            *c = 0;
        }
    }
}

/// Query free device VRAM using cuMemGetInfo_v2.
/// Returns 0 on failure (caller treats it as "no headroom").
pub(crate) fn query_free_vram_bytes() -> usize {
    let mut free: usize = 0;
    let mut total: usize = 0;
    let rc = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free as *mut _, &mut total as *mut _) };
    if rc != 0 {
        eprintln!("[cutile] cuMemGetInfo_v2 failed (rc={rc}); falling back to max_batch=2");
        return 0;
    }
    free
}

/// Compute the maximum batch size the GPU can sustain for the batch decode graph.
///
/// Scratch tensors sized `[mb x dim]` and KV cache slots dominate VRAM per extra
/// sequence.  We query free VRAM after model weights are uploaded and divide by
/// the per-sequence cost, then clamp to [2, 16].
fn compute_max_batch(
    config: &ModelConfig,
    h_pad: usize,
    q_dim: usize,
    kv_dim: usize,
    inter: usize,
) -> usize {
    let gpu_max_seq_len = config
        .max_seq_len
        .min(crate::cutile_kv_cache::GPU_KV_MAX_SEQ_LEN);

    // Scratch tensors allocated once for the whole batch (flat [mb x dim], f32).
    // batch_hidden, batch_normed1, batch_normed2   -> 3 x h_pad
    // batch_gemv_q                                 -> q_dim
    // batch_gemv_k, batch_gemv_v                   -> 2 x kv_dim
    // batch_gemv_gate, batch_gemv_up               -> 2 x inter
    // batch_gemv_o, batch_gemv_down                -> 2 x h_pad
    // batch_oproj_in                               -> q_dim  (q_pad ~ q_dim)
    // batch_post_attn_add, batch_ffn_add           -> 2 x h_pad
    // batch_silu_out                               -> inter
    // batch_down_compact (worst case)              -> inter
    // Q8 scratch (qs_h + ds_h + qs_i + ds_i)      -> h_pad/4 + h_pad/32 + inter/4 + inter/32 (f32 elements in u32)
    // RmsnormScratch x3, silu_row_bufs, d_embed    -> approximated as h_pad
    // Total approximation (in f32 elements per extra sequence):
    let f32_per_extra = 3 * h_pad          // hidden, normed1, normed2
        + q_dim                            // gemv_q
        + 2 * kv_dim                       // gemv_k, gemv_v
        + 2 * inter                        // gemv_gate, gemv_up
        + 2 * h_pad                        // gemv_o, gemv_down
        + q_dim                            // oproj_in
        + 2 * h_pad                        // post_attn_add, ffn_add
        + inter                            // silu_out
        + inter                            // down_compact (worst case)
        + h_pad; // per-seq vecs + rmsnorm + silu_row

    let scratch_bytes_per_extra = f32_per_extra * std::mem::size_of::<f32>();

    // KV cache per extra sequence (f32 per layer per K and V, gpu_max_seq_len slots).
    let kv_cache_bytes_per_extra =
        config.num_layers * 2 * gpu_max_seq_len * kv_dim * std::mem::size_of::<f32>();

    let vram_per_extra = scratch_bytes_per_extra + kv_cache_bytes_per_extra;

    let free_vram = query_free_vram_bytes();
    // Reserve 1 GB headroom for cuTile workspace and driver overhead.
    let usable = free_vram.saturating_sub(1 << 30);

    let extra = if vram_per_extra > 0 {
        usable / vram_per_extra
    } else {
        0
    };
    let mb = (1 + extra).clamp(2, 16);

    eprintln!(
        "[cutile] batch graph max_batch={mb} \
        (scratch={:.1}MiB/seq, kv_cache={:.0}MiB/seq, free_vram={:.1}GB)",
        scratch_bytes_per_extra as f64 / (1 << 20) as f64,
        kv_cache_bytes_per_extra as f64 / (1 << 20) as f64,
        free_vram as f64 / (1u64 << 30) as f64,
    );

    mb
}

impl CutileGpuModel {
    // -- private helpers -------------------------------------------------------

    fn upload(
        matmul: &CutileMatMul,
        device_weights: &mut HashMap<String, DeviceWeight>,
        name: &str,
        data: &[f32],
        n: usize,
        k_raw: usize,
    ) -> Result<(), tempura_kernels::KernelError> {
        // sm_120 (Blackwell) cuTile JIT requires K to be a power-of-2.
        let k_pad = next_pow2(k_raw.div_ceil(BK) * BK);
        let padded: Arc<Vec<f32>> = if k_pad == k_raw {
            Arc::new(data.to_vec())
        } else {
            let mut v = vec![0.0f32; n * k_pad];
            for row in 0..n {
                v[row * k_pad..row * k_pad + k_raw]
                    .copy_from_slice(&data[row * k_raw..(row + 1) * k_raw]);
            }
            Arc::new(v)
        };

        let stream = matmul.stream();
        let tensor: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&padded)
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[n, k_pad])
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();

        if std::env::var("TEMPURA_DEBUG_UPLOAD").is_ok() {
            eprintln!("[upload] f32 {name}: n={n} k={k_raw} bytes={}", n * k_pad * 4);
        }
        device_weights.insert(
            name.to_string(),
            DeviceWeight {
                tensor,
                n,
                k_raw,
                k_pad,
            },
        );
        Ok(())
    }

    /// Dequantize a named tensor from `QuantizedWeights` to a plain f32 Vec.
    ///
    /// Returns `None` if the tensor is not present in `qw`.
    fn dequantize(qw: &QuantizedWeights, name: &str, n_elements: usize) -> Option<Vec<f32>> {
        use tempura_kernels::ggml::dequantize::dequantize_to_f32;
        use tempura_kernels::ggml::GgmlType;
        if let Some(f32_data) = qw.get_f32(name) {
            return Some(f32_data.to_vec());
        }
        if let Some((dtype, bytes)) = qw.get_typed(name) {
            return Some(dequantize_to_f32(dtype, bytes, n_elements));
        }
        // mmap-resident quantized tensors -- not in typed_tensors.
        if let Some(bytes) = qw.get_q4k(name) {
            return Some(dequantize_to_f32(GgmlType::Q4K, bytes, n_elements));
        }
        if let Some(bytes) = qw.get_q6k(name) {
            return Some(dequantize_to_f32(GgmlType::Q6K, bytes, n_elements));
        }
        if let Some(bytes) = qw.get_q2(name) {
            return Some(crate::gguf_loader::dequant_q2_0_pub(bytes, n_elements));
        }
        if let Some(bytes) = qw.get_f16(name) {
            return Some(dequantize_to_f32(GgmlType::F16, bytes, n_elements));
        }
        None
    }

    /// Upload a single projection weight, dequantizing first if necessary.
    fn maybe_upload(
        matmul: &CutileMatMul,
        device_weights: &mut HashMap<String, DeviceWeight>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<(), tempura_kernels::KernelError> {
        if let Some(data) = Self::dequantize(qw, name, n * k) {
            Self::upload(matmul, device_weights, name, &data, n, k)?;
        }
        Ok(())
    }

    /// Standard projection upload priority (Q4K -> Q6K -> Q2_0 -> f32
    /// dequant), shared by the layer loop's `try_proj` and the GDN geometry
    /// upload. Returns whether the weight landed in ANY device map.
    #[allow(clippy::too_many_arguments)]
    fn try_upload_proj_std(
        matmul: &CutileMatMul,
        dw: &mut HashMap<String, DeviceWeight>,
        dw_q4k: &mut HashMap<String, DeviceWeightQ4K>,
        dw_q6k: &mut HashMap<String, DeviceWeightQ6K>,
        dw_q2: &mut HashMap<String, DeviceWeightQ2>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<bool, tempura_kernels::KernelError> {
        if Self::maybe_upload_q4k(matmul.stream(), dw_q4k, qw, name, n, k)? {
            return Ok(true);
        }
        if Self::maybe_upload_q6k(matmul.stream(), dw_q6k, qw, name, n, k)? {
            return Ok(true);
        }
        if Self::maybe_upload_q2(matmul.stream(), dw_q2, qw, name, n, k)? {
            return Ok(true);
        }
        Self::maybe_upload(matmul, dw, qw, name, n, k)?;
        Ok(dw.contains_key(name))
    }

    /// Upload a Q2_0 weight in packed GPU format (no f32 dequantization).
    ///
    /// Converts the raw UPSTREAM ggml Q2_0 bytes (QK=64, 18 B/block: f16
    /// scale + 16 packed bytes) to the 5-u32-per-block GPU layout:
    ///   u32[0]    = f32 bits of block scale (f16 -> f32)
    ///   u32[1..5] = the 16 packed bytes as 4 little-endian u32 words
    /// (16 2-bit codes per word; element e of the block is bit-pair e%16 of
    /// word e/16 -- identical to the on-disk layout, so the data words are a
    /// byte-copy).
    ///
    /// The tensor bytes come from the TYPED registry (`get_typed`): upstream
    /// Q2_0 GGUFs register through `register_mmap_typed`, so `get_q2` (the
    /// dropped gen-1 PrismML mmap path) stays empty for them.
    ///
    /// Returns `false` (and does nothing) when the tensor is absent.
    /// TEMPURA_NO_Q2_GPU=1 bisects the packed upload off (the caller falls
    /// through to the exact f32-dequant path).
    fn maybe_upload_q2(
        stream: &std::sync::Arc<cuda_core::Stream>,
        device_weights_q2: &mut HashMap<String, DeviceWeightQ2>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<bool, tempura_kernels::KernelError> {
        if std::env::var("TEMPURA_NO_Q2_GPU").as_deref() == Ok("1") {
            eprintln!("[cutile] Q2_0 packed upload disabled (TEMPURA_NO_Q2_GPU=1)");
            return Ok(false);
        }
        // Upstream Q2_0 (Bonsai 2) serves through the typed registry; the
        // legacy gen-1 `get_q2` mmap path is dropped (nothing populates it
        // since the 2026-11-28 format switch).
        let bytes: &[u8] = match qw.get_typed(name) {
            Some((tempura_kernels::ggml::GgmlType::Q2_0, b)) => b,
            _ => return Ok(false),
        };
        Self::upload_q2_bytes(stream, device_weights_q2, name, bytes, n, k)?;
        Ok(true)
    }

    /// Pack raw GGUF upstream-Q2_0 block bytes (18 per block) into the GPU's
    /// 5-u32-per-block layout and upload.
    fn upload_q2_bytes(
        stream: &std::sync::Arc<cuda_core::Stream>,
        device_weights_q2: &mut HashMap<String, DeviceWeightQ2>,
        name: &str,
        bytes: &[u8],
        n: usize,
        k: usize,
    ) -> Result<(), tempura_kernels::KernelError> {
        use tempura_kernels::gpu_block_layout::{
            Q2_0_BLOCK_BYTES, Q2_0_PACKED_U32S, Q2_0_QK,
        };
        debug_assert!(
            k % Q2_0_QK == 0,
            "k={k} must be a multiple of Q2_0_QK={Q2_0_QK}"
        );
        let k_blocks = k / Q2_0_QK;
        let total_u32s = n * k_blocks * Q2_0_PACKED_U32S;
        let mut packed: Vec<u32> = Vec::with_capacity(total_u32s);

        for row in 0..n {
            for blk in 0..k_blocks {
                let off = (row * k_blocks + blk) * Q2_0_BLOCK_BYTES;
                let block = &bytes[off..off + Q2_0_BLOCK_BYTES];
                let d_bits = u16::from_le_bytes([block[0], block[1]]);
                packed.push(f16_bits_to_f32_inline(d_bits).to_bits());
                // Slots 1..5: the 16 qs bytes as 4 LE u32 words. The on-disk
                // 2-bit code layout (byte b holds elements 4b..4b+3 at bits
                // 2j) makes the LE u32 read EXACTLY the kernel's
                // word/bit-pair indexing -- no repacking needed.
                for w in 0..4usize {
                    packed.push(
                        (block[2 + w * 4] as u32)
                            | ((block[3 + w * 4] as u32) << 8)
                            | ((block[4 + w * 4] as u32) << 16)
                            | ((block[5 + w * 4] as u32) << 24),
                    );
                }
            }
        }
        debug_assert_eq!(packed.len(), total_u32s);

        let tensor: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[total_u32s])
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();

        if std::env::var("TEMPURA_DEBUG_UPLOAD").is_ok() {
            eprintln!(
                "[upload] q2_0 {name}: n={n} k_blocks={k_blocks} bytes={}",
                total_u32s * 4
            );
        }
        device_weights_q2.insert(
            name.to_string(),
            DeviceWeightQ2 {
                tensor,
                n,
                k_blocks,
            },
        );
        Ok(())
    }

    /// Upload a Q6_K weight in packed GPU format (no f32 dequantization).
    ///
    /// Converts the raw Q6_K bytes to the 53-u32-per-block compact GPU layout:
    ///   u32[0]      = f32 bits of block super-scale d (f16 -> f32)
    ///   u32[1..5]   = 4 u32 words: 16 group scales as bias-128 u8 (4 per u32)
    ///                 stored_byte = (scale_i8 as i32 + 128) as u8
    ///   u32[5..37]  = 32 u32 words: ql[0..128] in native GGUF order (4 per u32)
    ///   u32[37..53] = 16 u32 words: qh[0..64] in native GGUF order (4 per u32)
    ///
    /// Saves 35% DRAM vs the old 81-u32 expanded q_full format.
    /// Returns `false` (and does nothing) when the tensor is absent.
    fn maybe_upload_q6k(
        stream: &std::sync::Arc<cuda_core::Stream>,
        device_weights_q6k: &mut HashMap<String, DeviceWeightQ6K>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<bool, tempura_kernels::KernelError> {
        let bytes = match qw.get_q6k(name) {
            Some(b) => b,
            None => return Ok(false),
        };
        Self::upload_q6k_bytes(stream, device_weights_q6k, name, bytes, n, k)?;
        Ok(true)
    }

    /// Pack raw GGUF Q6_K block bytes (210 per block) into the GPU's
    /// 53-u32-per-block layout and upload.  Shared by the GGUF loader and
    /// the EAGLE head's host quantizer.
    fn upload_q6k_bytes(
        stream: &std::sync::Arc<cuda_core::Stream>,
        device_weights_q6k: &mut HashMap<String, DeviceWeightQ6K>,
        name: &str,
        bytes: &[u8],
        n: usize,
        k: usize,
    ) -> Result<(), tempura_kernels::KernelError> {
        debug_assert!(
            k % Q6K_QK == 0,
            "k={k} must be a multiple of Q6K_QK={Q6K_QK}"
        );
        let k_blocks = k / Q6K_QK;
        let total_u32s = n * k_blocks * Q6K_PACKED_U32S;
        let mut packed: Vec<u32> = Vec::with_capacity(total_u32s);

        // Q6_K on-disk block bytes (210 per block).
        const Q6K_BYTES: usize = 210;

        for row in 0..n {
            for blk in 0..k_blocks {
                let off = (row * k_blocks + blk) * Q6K_BYTES;
                let block = &bytes[off..off + Q6K_BYTES];

                let ql = &block[0..128];
                let qh = &block[128..192];
                let scales = &block[192..208];
                let d_bits = u16::from_le_bytes([block[208], block[209]]);
                let d_f32 = f16_bits_to_f32_inline(d_bits);

                // Slot 0: block super-scale as f32 bit pattern.
                packed.push(d_f32.to_bits());

                // Slots 1..5: 16 group scales as bias-128 u8, 4 per u32.
                for w in 0..4usize {
                    let b0 = ((scales[w * 4] as i8) as i32 + 128) as u8;
                    let b1 = ((scales[w * 4 + 1] as i8) as i32 + 128) as u8;
                    let b2 = ((scales[w * 4 + 2] as i8) as i32 + 128) as u8;
                    let b3 = ((scales[w * 4 + 3] as i8) as i32 + 128) as u8;
                    packed.push(
                        (b0 as u32)
                            | ((b1 as u32) << 8)
                            | ((b2 as u32) << 16)
                            | ((b3 as u32) << 24),
                    );
                }

                // Slots 5..37: ql[0..128] packed 4 u8 per u32 (native GGUF order).
                for i in 0..32usize {
                    let w = (ql[i * 4] as u32)
                        | ((ql[i * 4 + 1] as u32) << 8)
                        | ((ql[i * 4 + 2] as u32) << 16)
                        | ((ql[i * 4 + 3] as u32) << 24);
                    packed.push(w);
                }

                // Slots 37..53: qh[0..64] packed 4 u8 per u32 (native GGUF order).
                for i in 0..16usize {
                    let w = (qh[i * 4] as u32)
                        | ((qh[i * 4 + 1] as u32) << 8)
                        | ((qh[i * 4 + 2] as u32) << 16)
                        | ((qh[i * 4 + 3] as u32) << 24);
                    packed.push(w);
                }
            }
        }

        debug_assert_eq!(packed.len(), total_u32s);

        let tensor: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[n * k_blocks * Q6K_PACKED_U32S])
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();

        if std::env::var("TEMPURA_DEBUG_UPLOAD").is_ok() {
            eprintln!("[upload] q6k {name}: n={n} k_blocks={k_blocks} bytes={}", total_u32s * 4);
        }
        device_weights_q6k.insert(
            name.to_string(),
            DeviceWeightQ6K {
                tensor,
                n,
                k_blocks,
            },
        );
        Ok(())
    }

    /// Upload a Q4_K weight from RAW GGUF block bytes -- the caller owns
    /// the byte slice (the MLA per-head v_b slices of the fused 3D blob,
    /// whose head-major byte ranges are contiguous).  `raw` selects the
    /// 36-u32 native GGUF layout (the oxide v4 kernels; MUST match the
    /// oxide.uses_raw_gguf flag the prefill-batch dispatch checks) vs the
    /// 42-u32 packed layout.
    fn upload_q4k_bytes(
        stream: &std::sync::Arc<cuda_core::Stream>,
        device_weights_q4k: &mut HashMap<String, DeviceWeightQ4K>,
        name: &str,
        bytes: &[u8],
        n: usize,
        k: usize,
        raw: bool,
    ) -> Result<(), tempura_kernels::KernelError> {
        debug_assert!(
            k % Q4K_BLOCK_SIZE == 0,
            "k={k} must be a multiple of Q4K_BLOCK_SIZE={Q4K_BLOCK_SIZE}"
        );
        let k_blocks = k / Q4K_BLOCK_SIZE;
        let expected_bytes = n * k_blocks * Q4K_BLOCK_BYTES;
        if bytes.len() != expected_bytes {
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "upload_q4k_bytes {name}: expected {expected_bytes} bytes (n={n} k={k}), got {}",
                bytes.len()
            )));
        }
        if raw {
            // 144 bytes = 36 u32s per block, byte-reinterpreted (the
            // maybe_upload_q4k_raw layout).
            let raw_u32: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let tensor: Arc<Tensor<u32>> =
                api::copy_host_vec_to_device(&Arc::new(raw_u32))
                    .sync_on(stream)
                    .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
                    .reshape(&[n * k_blocks * 36])
                    .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
                    .into();
            device_weights_q4k.insert(
                name.to_string(),
                DeviceWeightQ4K {
                    tensor,
                    n,
                    k_blocks,
                    uses_raw_gguf: true,
                },
            );
            return Ok(());
        }
        let total_u32s = n * k_blocks * Q4K_PACKED_U32S;
        let mut packed: Vec<u32> = Vec::with_capacity(total_u32s);

        for row in 0..n {
            for blk in 0..k_blocks {
                let off = (row * k_blocks + blk) * Q4K_BLOCK_BYTES;
                let block = &bytes[off..off + Q4K_BLOCK_BYTES];

                let d_f16 = u16::from_le_bytes([block[0], block[1]]);
                packed.push(f16_bits_to_f32_inline(d_f16).to_bits());
                let dmin_f16 = u16::from_le_bytes([block[2], block[3]]);
                packed.push(f16_bits_to_f32_inline(dmin_f16).to_bits());

                let ps = &block[4..16];
                let mut sc = [0u8; 8];
                let mut m = [0u8; 8];
                for i in 0..4usize {
                    sc[i] = ps[i] & 0x3F;
                    sc[i + 4] = ((ps[i + 8] & 0x0F) | ((ps[i] >> 6) << 4)) & 0x3F;
                    m[i] = ps[i + 4] & 0x3F;
                    m[i + 4] = ((ps[i + 8] >> 4) | ((ps[i + 4] >> 6) << 4)) & 0x3F;
                }
                for j in 0..4usize {
                    packed.push(sc[2 * j] as u32 | ((sc[2 * j + 1] as u32) << 8));
                }
                for j in 0..4usize {
                    packed.push(m[2 * j] as u32 | ((m[2 * j + 1] as u32) << 8));
                }
                let qs = &block[16..144];
                for w in 0..32usize {
                    let b0 = qs[w * 4] as u32;
                    let b1 = qs[w * 4 + 1] as u32;
                    let b2 = qs[w * 4 + 2] as u32;
                    let b3 = qs[w * 4 + 3] as u32;
                    packed.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                }
            }
        }

        debug_assert_eq!(packed.len(), total_u32s);
        let tensor: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[n * k_blocks * Q4K_PACKED_U32S])
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();
        if std::env::var("TEMPURA_DEBUG_UPLOAD").is_ok() {
            eprintln!("[upload] q4k-bytes {name}: n={n} k={k} bytes={}", total_u32s * 4);
        }
        device_weights_q4k.insert(
            name.to_string(),
            DeviceWeightQ4K {
                tensor,
                n,
                k_blocks,
                uses_raw_gguf: false,
            },
        );
        Ok(())
    }

    /// Requantize an f32 weight into the GPU Q6_K format with the K axis
    /// ZERO-PADDED up to a multiple of 256 (MLA MoE: the Q8_0 expert
    /// down-projections have k=1408, not Q4K/Q6K-divisible and unsupported
    /// by any GPU weight format -- the values are dequantized to f32 and
    /// re-encoded at Q6K-class precision with k_store = 1536; the padded
    /// tail is exactly zero and the caller zero-pads the activations to
    /// match).  `weights` is [n][k] row-major; `k_store` must be a multiple
    /// of Q6K_QK and >= k.
    ///
    /// Encoder (naive uniform, ~Q6_K-class RMSE): per 256-block,
    /// d = amax/(31*127) so the largest 16-group runs sc=127, and each
    /// group's scale is sc_g = round(amax_g/(31*d)) clamped to [1,127];
    /// q = round(w/(d*sc)) + 32 clamped to [0,63].  NOT ggml's
    /// make_qx_quants search -- good enough that the double-quantization
    /// (Q8_0 -> f32 -> this) stays inside the ppl gate; the unit test
    /// bounds the round-trip error vs the Q6K reference class.
    /// The encoder half of [`Self::upload_q6k_requant_padded`] (extracted
    /// for the grouped MoE down blob -- the mla-fast4 contiguous
    /// [n_experts, n, k_blocks, 53-u32] concat built from the SAME
    /// per-expert encoding, so the blob bytes are identical to the
    /// per-expert uploads').
    fn encode_q6k_padded(
        weights: &[f32],
        n: usize,
        k: usize,
        k_store: usize,
    ) -> Result<Vec<u32>, tempura_kernels::KernelError> {
        if k_store % Q6K_QK != 0 || k_store < k || weights.len() != n * k {
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "encode_q6k_padded: n={n} k={k} k_store={k_store} len={}",
                weights.len()
            )));
        }
        let k_blocks = k_store / Q6K_QK;
        let total_u32s = n * k_blocks * Q6K_PACKED_U32S;
        let mut packed: Vec<u32> = Vec::with_capacity(total_u32s);

        let mut vals = [0.0f32; Q6K_QK];
        let mut scales = [0i8; 16];
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for row in 0..n {
            for blk in 0..k_blocks {
                let base = blk * Q6K_QK;
                for (i, v) in vals.iter_mut().enumerate() {
                    let idx = base + i;
                    *v = if idx < k { weights[row * k + idx] } else { 0.0 };
                }
                // Per-block super-scale + 16 group scales.
                let mut amax = 0.0f32;
                for &v in vals.iter() {
                    amax = amax.max(v.abs());
                }
                let d = if amax > 0.0 { amax / (31.0 * 127.0) } else { 0.0 };
                for g in 0..16usize {
                    let mut gmax = 0.0f32;
                    for l in 0..16usize {
                        gmax = gmax.max(vals[g * 16 + l].abs());
                    }
                    // CEIL, not nearest: a nearest-rounded sc can leave a
                    // group's values outside the +/-31 code range, and the
                    // clamped encode then CLIPS them (found on the real
                    // V2-Lite expert downs: outlier blocks produced ~12%
                    // output errors).  ceil guarantees no clipping at a
                    // slightly coarser step for small groups.
                    let sc = if d > 0.0 {
                        (gmax / (31.0 * d)).ceil().clamp(1.0, 127.0) as i8
                    } else {
                        1
                    };
                    scales[g] = sc;
                }
                // Codes + ql/qh packing (the ggml Q6_K byte layout this
                // repo's dequantizer reads: element `within` ->
                // half=within/128, sub=(within%128)/32, l=within%32).
                for within in 0..Q6K_QK {
                    let half = within / 128;
                    let sub = (within % 128) / 32;
                    let l = within % 32;
                    let g = within / 16;
                    let step = d * scales[g] as f32;
                    let q = if step > 0.0 {
                        ((vals[within] / step).round() as i64 + 32).clamp(0, 63) as u8
                    } else {
                        32
                    };
                    let ql_idx = half * 64 + l + (sub % 2) * 32;
                    let nibble = q & 0xF;
                    let shift = (sub / 2) * 4;
                    // Two subs share one ql byte at nibbles 0 and 4.
                    ql[ql_idx] |= nibble << shift;
                    let qh_idx = half * 32 + l;
                    qh[qh_idx] |= (q >> 4) << (sub * 2);
                }
                // GPU packed layout (see upload_q6k_bytes).
                packed.push(d.to_bits());
                for w in 0..4usize {
                    let b0 = ((scales[w * 4] as i32 + 128) as u8) as u32;
                    let b1 = ((scales[w * 4 + 1] as i32 + 128) as u8) as u32;
                    let b2 = ((scales[w * 4 + 2] as i32 + 128) as u8) as u32;
                    let b3 = ((scales[w * 4 + 3] as i32 + 128) as u8) as u32;
                    packed.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                }
                for i in 0..32usize {
                    let w = (ql[i * 4] as u32)
                        | ((ql[i * 4 + 1] as u32) << 8)
                        | ((ql[i * 4 + 2] as u32) << 16)
                        | ((ql[i * 4 + 3] as u32) << 24);
                    packed.push(w);
                }
                for i in 0..16usize {
                    let w = (qh[i * 4] as u32)
                        | ((qh[i * 4 + 1] as u32) << 8)
                        | ((qh[i * 4 + 2] as u32) << 16)
                        | ((qh[i * 4 + 3] as u32) << 24);
                    packed.push(w);
                }
                ql.fill(0);
                qh.fill(0);
            }
        }
        debug_assert_eq!(packed.len(), total_u32s);
        Ok(packed)
    }

    fn upload_q6k_requant_padded(
        stream: &std::sync::Arc<cuda_core::Stream>,
        device_weights_q6k: &mut HashMap<String, DeviceWeightQ6K>,
        name: &str,
        weights: &[f32],
        n: usize,
        k: usize,
        k_store: usize,
    ) -> Result<(), tempura_kernels::KernelError> {
        if k_store % Q6K_QK != 0 || k_store < k || weights.len() != n * k {
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "upload_q6k_requant_padded {name}: n={n} k={k} k_store={k_store} len={}",
                weights.len()
            )));
        }
        let k_blocks = k_store / Q6K_QK;
        let total_u32s = n * k_blocks * Q6K_PACKED_U32S;
        let packed = Self::encode_q6k_padded(weights, n, k, k_store)?;

        let tensor: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[n * k_blocks * Q6K_PACKED_U32S])
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();
        if std::env::var("TEMPURA_DEBUG_UPLOAD").is_ok() {
            eprintln!("[upload] q6k-requant {name}: n={n} k={k} k_store={k_store} bytes={}", total_u32s * 4);
        }
        device_weights_q6k.insert(
            name.to_string(),
            DeviceWeightQ6K {
                tensor,
                n,
                k_blocks,
            },
        );
        Ok(())
    }

    /// Upload a Q4_K weight in packed GPU format (no f32 dequantization on the host).
    ///
    /// Converts the raw Q4_K bytes to the 42-u32-per-block GPU layout:
    ///   u32[0]      = f32 bits of d (f16 -> f32)
    ///   u32[1]      = f32 bits of dmin (f16 -> f32)
    ///   u32[2+j]    = sc[2*j] | (sc[2*j+1]<<8)  for j=0..4  (unpacked 6-bit scales)
    ///   u32[6+j]    = m[2*j]  | (m[2*j+1]<<8)   for j=0..4  (unpacked 6-bit mins)
    ///   u32[10..42] = 32 u32 words holding qs[0..128] (4 bytes per u32, little-endian)
    ///
    /// Returns `false` (and does nothing) when the tensor is absent.
    fn maybe_upload_q4k(
        stream: &std::sync::Arc<cuda_core::Stream>,
        device_weights_q4k: &mut HashMap<String, DeviceWeightQ4K>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<bool, tempura_kernels::KernelError> {
        let bytes = match qw.get_q4k(name) {
            Some(b) => b,
            None => return Ok(false),
        };

        debug_assert!(
            k % Q4K_BLOCK_SIZE == 0,
            "k={k} must be a multiple of Q4K_BLOCK_SIZE={Q4K_BLOCK_SIZE}"
        );
        let k_blocks = k / Q4K_BLOCK_SIZE;
        let expected_bytes = n * k_blocks * Q4K_BLOCK_BYTES;
        if bytes.len() != expected_bytes {
            eprintln!(
                "[q4k] {name}: expected {expected_bytes} bytes (n={n} k={k}), got {} -- \
                 shape mismatch (hybrid SSM model?), skipping Q4K upload",
                bytes.len()
            );
            return Ok(false);
        }
        let total_u32s = n * k_blocks * Q4K_PACKED_U32S;
        let mut packed: Vec<u32> = Vec::with_capacity(total_u32s);

        for row in 0..n {
            for blk in 0..k_blocks {
                let off = (row * k_blocks + blk) * Q4K_BLOCK_BYTES;
                let block = &bytes[off..off + Q4K_BLOCK_BYTES];

                // u32[0]: d as f32 bits
                let d_f16 = u16::from_le_bytes([block[0], block[1]]);
                packed.push(f16_bits_to_f32_inline(d_f16).to_bits());

                // u32[1]: dmin as f32 bits
                let dmin_f16 = u16::from_le_bytes([block[2], block[3]]);
                packed.push(f16_bits_to_f32_inline(dmin_f16).to_bits());

                // Unpack the 12-byte scale blob into 8 sc and 8 m values.
                // Mirrors q4k_unpack_scales in cutile_quantized_gemm.rs.
                let ps = &block[4..16];
                let mut sc = [0u8; 8];
                let mut m = [0u8; 8];
                for i in 0..4usize {
                    sc[i] = ps[i] & 0x3F;
                    sc[i + 4] = ((ps[i + 8] & 0x0F) | ((ps[i] >> 6) << 4)) & 0x3F;
                    m[i] = ps[i + 4] & 0x3F;
                    m[i + 4] = ((ps[i + 8] >> 4) | ((ps[i + 4] >> 6) << 4)) & 0x3F;
                }

                // u32[2..6]: scale pairs sc[2*j] | (sc[2*j+1]<<8) for j=0..4
                for j in 0..4usize {
                    packed.push(sc[2 * j] as u32 | ((sc[2 * j + 1] as u32) << 8));
                }
                // u32[6..10]: min pairs m[2*j] | (m[2*j+1]<<8) for j=0..4
                for j in 0..4usize {
                    packed.push(m[2 * j] as u32 | ((m[2 * j + 1] as u32) << 8));
                }

                // u32[10..42]: 32 u32s holding qs[0..128] (128 bytes, 4 bytes per word)
                let qs = &block[16..144];
                for w in 0..32usize {
                    let b0 = qs[w * 4] as u32;
                    let b1 = qs[w * 4 + 1] as u32;
                    let b2 = qs[w * 4 + 2] as u32;
                    let b3 = qs[w * 4 + 3] as u32;
                    packed.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                }
            }
        }

        debug_assert_eq!(packed.len(), total_u32s);

        let tensor: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[n * k_blocks * Q4K_PACKED_U32S])
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();

        if std::env::var("TEMPURA_DEBUG_UPLOAD").is_ok() {
            eprintln!("[upload] q4k {name}: n={n} k_blocks={k_blocks} bytes={}", total_u32s * 4);
        }
        device_weights_q4k.insert(
            name.to_string(),
            DeviceWeightQ4K {
                tensor,
                n,
                k_blocks,
                uses_raw_gguf: false,
            },
        );
        Ok(true)
    }

    /// Upload Q4K weights in raw GGUF 36-u32 format (for q4k_gemv_decode_q8_v3r kernel).
    /// 14% less DRAM than the 42-u32 packed format (144 bytes vs 168 bytes per block).
    fn maybe_upload_q4k_raw(
        stream: &std::sync::Arc<cuda_core::Stream>,
        device_weights_q4k: &mut HashMap<String, DeviceWeightQ4K>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<bool, tempura_kernels::KernelError> {
        let bytes = match qw.get_q4k(name) {
            Some(b) => b,
            None => return Ok(false),
        };
        debug_assert_eq!(k % Q4K_BLOCK_SIZE, 0);
        let k_blocks = k / Q4K_BLOCK_SIZE;
        // Each raw GGUF block is exactly 144 bytes = 36 u32s.
        let expected_bytes = n * k_blocks * 144;
        if bytes.len() != expected_bytes {
            // Shape mismatch -- e.g. hybrid models (qwen35/Mamba) where attention layers
            // store a non-standard Q dim (12288 vs expected 6144 for n_heads*head_dim).
            // Fall back to f32 dequantized path rather than crashing with a cuTile reshape error.
            eprintln!(
                "[q4k_raw] {name}: expected {expected_bytes} bytes (n={n} k={k} k_blocks={k_blocks}), \
                 got {} -- likely unsupported architecture (hybrid SSM or non-standard Q dim), skipping Q4K upload",
                bytes.len()
            );
            return Ok(false);
        }
        // Reinterpret raw bytes as u32 (blocks are 4-byte aligned in GGUF).
        // Alignment check: GGUF tensor data must be 4-byte aligned for u32 reinterpretation.
        let ptr_offset = bytes.as_ptr() as usize % 4;
        if std::env::var("TEMPURA_DEBUG_V3R").is_ok() || ptr_offset != 0 {
            eprintln!(
                "[v3r] {} bytes={} align_offset={} first_block_u32[0..4]={:08x?}",
                name,
                bytes.len(),
                ptr_offset,
                [
                    u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
                    u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
                    u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                    u32::from_le_bytes(bytes[12..16].try_into().unwrap())
                ]
            );
        }
        // Use safe byte-by-byte copy to avoid alignment UB if ptr is not 4-byte aligned.
        let raw_u32: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if std::env::var("TEMPURA_MLA_DUMP").is_ok()
            && name == "model.layers.0.self_attn.q_proj.weight"
        {
            std::fs::write("/tmp/mla-dump-qproj-bytes.bin", bytes).unwrap();
            eprintln!("[MLA DUMP] q_proj raw bytes ({}B) written", bytes.len());
        }
        let tensor: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(raw_u32))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[n * k_blocks * 36])
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();
        if std::env::var("TEMPURA_DEBUG_UPLOAD").is_ok() {
            eprintln!("[upload] q4k-raw {name}: n={n} k_blocks={k_blocks} bytes={}", n * k_blocks * 144);
        }
        device_weights_q4k.insert(
            name.to_string(),
            DeviceWeightQ4K {
                tensor,
                n,
                k_blocks,
                uses_raw_gguf: true,
            },
        );
        Ok(true)
    }

    /// Quantize BF16 or F16 weights to MXFP4 (E2M1 packed nibbles + UE8M0 block scales)
    /// and upload the result to the GPU as two separate u8 tensors.
    ///
    /// `dtype` controls the source interpretation: `"bf16"` or `"f16"`.
    ///
    /// Returns `false` (and does nothing) when the tensor is absent in `qw`.
    fn maybe_upload_mxfp4(
        stream: &Arc<Stream>,
        device_weights_mxfp4: &mut HashMap<String, DeviceWeightMxfp4>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
        dtype: &str,
    ) -> Result<bool, tempura_kernels::KernelError> {
        use tempura_kernels::mxfp4::{
            bf16_bytes_to_f32, f16_bytes_to_f32, quantize_row_to_mxfp4, MXFP4_BLOCK_SIZE,
        };

        let raw_bytes: &[u8] = match dtype {
            "bf16" => match qw.get_f16(name) {
                Some(b) if b.len() == n * k * 2 => b,
                Some(_) | None => return Ok(false),
            },
            "f16" => match qw.get_f16(name) {
                Some(b) if b.len() == n * k * 2 => b,
                Some(_) | None => return Ok(false),
            },
            "f32" => {
                // f32 path: go through get_f32 and convert directly.
                let f32_data = match qw.get_f32(name) {
                    Some(d) if d.len() == n * k => d,
                    Some(_) | None => return Ok(false),
                };
                if k % MXFP4_BLOCK_SIZE != 0 {
                    return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                        "MXFP4 requires k={k} to be a multiple of block_size={MXFP4_BLOCK_SIZE}"
                    )));
                }
                let k_blocks32 = k / MXFP4_BLOCK_SIZE;
                let mut all_packed: Vec<u8> = Vec::with_capacity(n * k / 2);
                let mut all_scales: Vec<u8> = Vec::with_capacity(n * k_blocks32);
                for row in 0..n {
                    let row_data = &f32_data[row * k..(row + 1) * k];
                    let (p, s) = quantize_row_to_mxfp4(row_data);
                    all_packed.extend_from_slice(&p);
                    all_scales.extend_from_slice(&s);
                }
                let packed_tensor: Arc<Tensor<u8>> =
                    api::copy_host_vec_to_device(&Arc::new(all_packed))
                        .sync_on(stream)
                        .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
                        .into();
                let scales_tensor: Arc<Tensor<u8>> =
                    api::copy_host_vec_to_device(&Arc::new(all_scales))
                        .sync_on(stream)
                        .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
                        .into();
                device_weights_mxfp4.insert(
                    name.to_string(),
                    DeviceWeightMxfp4 {
                        packed: packed_tensor,
                        scales: scales_tensor,
                        n,
                        k_blocks32,
                    },
                );
                return Ok(true);
            }
            other => {
                return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                    "maybe_upload_mxfp4: unsupported dtype '{other}'; use 'bf16', 'f16', or 'f32'"
                )));
            }
        };

        if k % MXFP4_BLOCK_SIZE != 0 {
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "MXFP4 requires k={k} to be a multiple of block_size={MXFP4_BLOCK_SIZE}"
            )));
        }
        let k_blocks32 = k / MXFP4_BLOCK_SIZE;

        // Convert bytes to f32 according to the declared dtype.
        let f32_vals: Vec<f32> = match dtype {
            "bf16" => bf16_bytes_to_f32(raw_bytes),
            _ => f16_bytes_to_f32(raw_bytes),
        };

        debug_assert_eq!(f32_vals.len(), n * k);

        let mut all_packed: Vec<u8> = Vec::with_capacity(n * k / 2);
        let mut all_scales: Vec<u8> = Vec::with_capacity(n * k_blocks32);
        for row in 0..n {
            let row_data = &f32_vals[row * k..(row + 1) * k];
            let (p, s) = quantize_row_to_mxfp4(row_data);
            all_packed.extend_from_slice(&p);
            all_scales.extend_from_slice(&s);
        }

        debug_assert_eq!(all_packed.len(), n * k / 2);
        debug_assert_eq!(all_scales.len(), n * k_blocks32);

        let packed_tensor: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(all_packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();
        let scales_tensor: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(all_scales))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();

        device_weights_mxfp4.insert(
            name.to_string(),
            DeviceWeightMxfp4 {
                packed: packed_tensor,
                scales: scales_tensor,
                n,
                k_blocks32,
            },
        );
        Ok(true)
    }

    /// Dequantize a Q4K weight row from GGUF bytes to f32, then quantize to MXFP4 tiled
    /// kernel layout and upload to GPU.
    ///
    /// `n` and `k` are the weight matrix shape [N, K].
    /// `k` must be a multiple of 64, `n` must be a multiple of 8.
    ///
    /// Returns `false` when the tensor is absent in `qw` or dimensions are incompatible.
    fn maybe_upload_mxfp4_tiled_from_q4k(
        stream: &Arc<Stream>,
        dw_mxfp4_tiled: &mut HashMap<String, DeviceWeightMxfp4Tiled>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<bool, tempura_kernels::KernelError> {
        use tempura_kernels::ggml::blocks::{BlockQ4K, BLOCK_Q4K_SIZE};
        use tempura_kernels::ggml::dequantize::dequantize_row_q4_k;
        use tempura_kernels::mxfp4::quantize_matrix_to_mxfp4_tiled;

        if n % 8 != 0 || k % 64 != 0 {
            return Ok(false);
        }
        let k_blocks = k / 256; // Q4K block size is 256 elements
        if k_blocks == 0 {
            return Ok(false);
        }
        let raw = match qw.get_q4k(name) {
            Some(b) if b.len() == n * k_blocks * BLOCK_Q4K_SIZE => b,
            _ => return Ok(false),
        };

        // Dequantize all N rows from Q4K to f32.
        let mut f32_weights = vec![0.0f32; n * k];
        let blocks_per_row = k_blocks;
        for row in 0..n {
            let block_start = row * blocks_per_row;
            let blocks = unsafe {
                std::slice::from_raw_parts(
                    raw.as_ptr().add(block_start * BLOCK_Q4K_SIZE) as *const BlockQ4K,
                    blocks_per_row,
                )
            };
            dequantize_row_q4_k(blocks, &mut f32_weights[row * k..(row + 1) * k]);
        }

        // Quantize to MXFP4 tiled kernel layout.
        let (packed, tiled_scales) = quantize_matrix_to_mxfp4_tiled(&f32_weights, n, k);

        let packed_tensor: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();
        let scales_tensor: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(tiled_scales))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();

        dw_mxfp4_tiled.insert(
            name.to_string(),
            DeviceWeightMxfp4Tiled {
                packed: packed_tensor,
                tiled_scales: scales_tensor,
                n,
                k,
            },
        );
        Ok(true)
    }

    /// Load Q6K weights from a GGUF mmap, dequant Q6K -> f32 -> MXFP4, and
    /// upload the tiled kernel layout to the GPU.
    ///
    /// Q6K is 6.5-bit and MXFP4 is 4-bit -- unlike the Q4K (4.5-bit) and BF16
    /// (f32-exact) variants this is a LOSSY double-quantization.  It exists
    /// because the q6k sm120 batch GEMV caps at 16 rows per launch (shared-
    /// memory reduction area), so an m-row prefill chunk re-reads the full
    /// weight matrix once per 16 rows at ~40% DRAM efficiency: down_proj was
    /// 77% of prefill GPU time (nsys, 2026-10-28).  Decode (m=1) keeps the
    /// exact Q6K kpar GEMV; TEMPURA_NO_GPU_PREFILL=1 keeps the exact
    /// host-dequant prefill path.
    ///
    /// `n` must be a multiple of 8, `k` a multiple of 64.
    /// Returns `false` when the tensor is absent in `qw` or dimensions are
    /// incompatible.
    fn maybe_upload_mxfp4_tiled_from_q6k(
        stream: &Arc<Stream>,
        dw_mxfp4_tiled: &mut HashMap<String, DeviceWeightMxfp4Tiled>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<bool, tempura_kernels::KernelError> {
        use tempura_kernels::ggml::blocks::{BlockQ6K, BLOCK_Q6K_SIZE};
        use tempura_kernels::ggml::dequantize::dequantize_row_q6_k;
        use tempura_kernels::mxfp4::quantize_matrix_to_mxfp4_tiled;

        if n % 8 != 0 || k % 64 != 0 {
            return Ok(false);
        }
        let k_blocks = k / 256; // Q6K block size is 256 elements
        if k_blocks == 0 {
            return Ok(false);
        }
        let raw = match qw.get_q6k(name) {
            Some(b) if b.len() == n * k_blocks * BLOCK_Q6K_SIZE => b,
            _ => return Ok(false),
        };

        // Dequantize all N rows from Q6K to f32.
        let mut f32_weights = vec![0.0f32; n * k];
        let blocks_per_row = k_blocks;
        for row in 0..n {
            let block_start = row * blocks_per_row;
            let blocks = unsafe {
                std::slice::from_raw_parts(
                    raw.as_ptr().add(block_start * BLOCK_Q6K_SIZE) as *const BlockQ6K,
                    blocks_per_row,
                )
            };
            dequantize_row_q6_k(blocks, &mut f32_weights[row * k..(row + 1) * k]);
        }

        // Quantize to MXFP4 tiled kernel layout.
        let (packed, tiled_scales) = quantize_matrix_to_mxfp4_tiled(&f32_weights, n, k);

        let packed_tensor: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();
        let scales_tensor: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(tiled_scales))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();

        dw_mxfp4_tiled.insert(
            name.to_string(),
            DeviceWeightMxfp4Tiled {
                packed: packed_tensor,
                tiled_scales: scales_tensor,
                n,
                k,
            },
        );
        Ok(true)
    }

    /// Load BF16 weights from a GGUF mmap, convert BF16->f32->MXFP4, and upload
    /// the tiled kernel layout to the GPU.
    ///
    /// BF16 is an exact truncation of f32 (upper 16 bits), so conversion is lossless
    /// within the f32 range -- no quantization error beyond the original BF16 precision.
    ///
    /// `n` and `k` are the weight matrix shape [N, K].
    /// `k` must be a multiple of 64, `n` must be a multiple of 8.
    ///
    /// Returns `false` when the tensor is absent in `qw` or dimensions are incompatible.
    fn maybe_upload_mxfp4_tiled_from_bf16(
        stream: &Arc<Stream>,
        dw_mxfp4_tiled: &mut HashMap<String, DeviceWeightMxfp4Tiled>,
        qw: &QuantizedWeights,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<bool, tempura_kernels::KernelError> {
        use tempura_kernels::mxfp4::{bf16_bytes_to_f32, quantize_matrix_to_mxfp4_tiled};

        if n % 8 != 0 || k % 64 != 0 {
            return Ok(false);
        }
        let raw = match qw.get_bf16(name) {
            Some(b) if b.len() == n * k * 2 => b,
            _ => return Ok(false),
        };

        // BF16 -> f32: exact upcast, no information loss beyond original BF16 precision.
        let f32_weights = bf16_bytes_to_f32(raw);
        debug_assert_eq!(f32_weights.len(), n * k);

        let (packed, tiled_scales) = quantize_matrix_to_mxfp4_tiled(&f32_weights, n, k);

        let packed_tensor: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(packed))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();
        let scales_tensor: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(tiled_scales))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();

        dw_mxfp4_tiled.insert(
            name.to_string(),
            DeviceWeightMxfp4Tiled {
                packed: packed_tensor,
                tiled_scales: scales_tensor,
                n,
                k,
            },
        );
        Ok(true)
    }

    /// Upload a norm weight vector from a host slice to a 1-D device tensor of
    /// `h_pad` elements, zero-padding from `h` to `h_pad` if necessary.
    fn upload_norm_weight(
        stream: &Arc<Stream>,
        norm_weights: &mut HashMap<String, Arc<Tensor<f32>>>,
        name: &str,
        data: &[f32],
        h: usize,
        h_pad: usize,
    ) -> Result<(), tempura_kernels::KernelError> {
        let padded: Vec<f32> = if h_pad == h {
            data.to_vec()
        } else {
            let mut v = vec![0.0f32; h_pad];
            v[..h].copy_from_slice(data);
            v
        };
        let tensor: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(padded))
            .sync_on(stream)
            .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
            .into();
        norm_weights.insert(name.to_string(), tensor);
        Ok(())
    }

    /// Upload the GDN weight set for the GPU DeltaNet path (see the
    /// `GdnGpuState` doc). Returns None when any required piece is absent
    /// or the geometry is outside the kernels' envelope (non-pow2
    /// head_dim), leaving the host bridge in charge.
    #[allow(clippy::too_many_arguments)]
    fn upload_gdn(
        matmul: &CutileMatMul,
        qw: &QuantizedWeights,
        config: &ModelConfig,
        dw: &mut HashMap<String, DeviceWeight>,
        dw_q4k: &mut HashMap<String, DeviceWeightQ4K>,
        dw_q6k: &mut HashMap<String, DeviceWeightQ6K>,
        dw_q2: &mut HashMap<String, DeviceWeightQ2>,
    ) -> Result<Option<GdnGpuState>, tempura_kernels::KernelError> {
        let stream = matmul.stream();
        use tempura_kernels::quantized::{Q2_0_BLOCK_BYTES, Q2_0_BLOCK_SIZE};
        let h = config.hidden_size;
        let heads = config.deltanet_num_heads.unwrap_or(config.num_kv_heads);
        let hd = config.deltanet_head_dim.unwrap_or(config.head_dim);
        let dn_dim = heads * hd;
        if !hd.is_power_of_two() || heads == 0 {
            // The cutile tile dims ([HD] tiles) must be powers of two.
            return Ok(None);
        }
        let kinds = config.layer_kinds.as_ref().unwrap();

        // Weight-column derivation, mirroring deltanet_host.
        let proj_cols = |name: &str| -> Option<usize> {
            if let Some(c) = qw.typed_out_cols(name, h) {
                return Some(c);
            }
            let qb = qw.get_q2(name).map(|w| w.len()).unwrap_or(0);
            if qb > 0 {
                return Some(qb / Q2_0_BLOCK_BYTES * Q2_0_BLOCK_SIZE / h);
            }
            qw.get_f32(name).map(|w| w.len() / h)
        };

        let upl = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>, tempura_kernels::KernelError> {
            Ok(api::copy_host_vec_to_device(&Arc::new(v))
                .sync_on(stream)
                .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
                .into())
        };

        let mut geom = Vec::new();
        let mut small: HashMap<String, Arc<Tensor<f32>>> = HashMap::new();
        let mut dn_layers = 0usize;
        for (layer, kind) in kinds.iter().enumerate() {
            if *kind != crate::config::LayerKind::DeltaNet {
                continue;
            }
            let p = format!("model.layers.{layer}");
            let in_proj_name = format!("{p}.ssm.in_proj.weight");
            let qkv_name = format!("{p}.ssm.qkv_proj.weight");
            let gate_name = format!("{p}.ssm.gate_proj.weight");
            let ba_name = format!("{p}.ssm.beta_alpha.weight");
            let alpha_name = format!("{p}.ssm.alpha.weight");
            let beta_name = format!("{p}.ssm.beta.weight");
            let out_proj_name = format!("{p}.ssm.out_proj.weight");

            let has_in_proj = proj_cols(&in_proj_name).is_some();
            let qkv_cols = proj_cols(&qkv_name);
            let has_qkv = qkv_cols.is_some();
            if !has_in_proj && !has_qkv {
                return Ok(None);
            }
            let qkv_cols = qkv_cols.unwrap_or(4 * dn_dim);
            let key_dim = if has_qkv && qkv_cols > dn_dim {
                (qkv_cols - dn_dim) / 2
            } else {
                dn_dim
            };
            let conv_dim = 2 * key_dim + dn_dim;

            // conv1d (F32 [K, conv_dim] in GGUF = [conv_dim, K] ch-major
            // in the flat vec -- deltanet_host indexes conv_w[ch*K + ki]).
            // F32-only, mirroring deltanet_host (its conv block is
            // likewise gated on get_f32).
            let conv_w = match qw.get_f32(&format!("{p}.ssm.conv1d.weight")) {
                Some(w) => w.to_vec(),
                None => return Ok(None),
            };
            if conv_w.is_empty() || conv_w.len() % conv_dim != 0 {
                return Ok(None);
            }
            let ks = conv_w.len() / conv_dim;
            // Transposed [K, conv_dim] upload (contiguous per-kernel-pass
            // channel tiles for gdn_conv).
            let mut w_t = vec![0.0f32; conv_w.len()];
            for ch in 0..conv_dim {
                for ki in 0..ks {
                    w_t[ki * conv_dim + ch] = conv_w[ch * ks + ki];
                }
            }
            if tempura_kernels::cutile_deltanet::CutileDeltaNet::conv_tile(
                if has_in_proj { 4 * dn_dim } else { qkv_cols },
                conv_dim,
            ) < 16
                && conv_dim % 16 != 0
            {
                return Ok(None);
            }
            small.insert(format!("{p}.ssm.conv1d.weight"), upl(w_t)?);
            if let Some(b) = Self::dequantize(qw, &format!("{p}.ssm.conv1d.bias"), conv_dim) {
                small.insert(format!("{p}.ssm.conv1d.bias"), upl(b)?);
            } else {
                small.insert(
                    format!("{p}.ssm.conv1d.bias"),
                    upl(vec![0.0f32; conv_dim])?,
                );
            }
            match Self::dequantize(qw, &format!("{p}.ssm.norm.weight"), hd) {
                Some(w) => {
                    small.insert(format!("{p}.ssm.norm.weight"), upl(w)?);
                }
                None => {
                    small.insert(format!("{p}.ssm.norm.weight"), upl(vec![1.0f32; hd])?);
                }
            }
            let a_log = qw
                .get_f32(&format!("{p}.ssm.A_log"))
                .map(|w| w.to_vec())
                .unwrap_or_else(|| vec![-1.0f32; heads]);
            small.insert(format!("{p}.ssm.A_log"), upl(a_log)?);
            let dtb = qw
                .get_f32(&format!("{p}.ssm.dt_proj.bias"))
                .map(|w| w.to_vec())
                .unwrap_or_else(|| vec![0.0f32; heads]);
            small.insert(format!("{p}.ssm.dt_proj.bias"), upl(dtb)?);

            // Projections through the STANDARD quant priority (Q4K -> Q6K ->
            // Q2_0 -> f32 dequant): the Bonsai GDN tensors are upstream Q2_0
            // and the f32 dequant of the 27B's 48 GDN layers does not fit
            // 32 GB VRAM (native Q2 does, ~9 GB total). k = h for the input
            // side, dn_dim for out_proj -- same chain as the FFN weights.
            fn landed(
                dw: &HashMap<String, DeviceWeight>,
                dw_q4k: &HashMap<String, DeviceWeightQ4K>,
                dw_q6k: &HashMap<String, DeviceWeightQ6K>,
                dw_q2: &HashMap<String, DeviceWeightQ2>,
                name: &str,
            ) -> bool {
                dw.contains_key(name)
                    || dw_q4k.contains_key(name)
                    || dw_q6k.contains_key(name)
                    || dw_q2.contains_key(name)
            }
            if has_in_proj {
                Self::try_upload_proj_std(matmul, dw, dw_q4k, dw_q6k, dw_q2, qw, &in_proj_name, 4 * dn_dim, h)?;
            } else {
                Self::try_upload_proj_std(matmul, dw, dw_q4k, dw_q6k, dw_q2, qw, &qkv_name, qkv_cols, h)?;
                Self::try_upload_proj_std(matmul, dw, dw_q4k, dw_q6k, dw_q2, qw, &gate_name, dn_dim, h)?;
            }
            let has_ba = proj_cols(&ba_name).is_some();
            if has_ba {
                Self::try_upload_proj_std(matmul, dw, dw_q4k, dw_q6k, dw_q2, qw, &ba_name, 2 * heads, h)?;
            } else {
                Self::try_upload_proj_std(matmul, dw, dw_q4k, dw_q6k, dw_q2, qw, &alpha_name, heads, h)?;
                Self::try_upload_proj_std(matmul, dw, dw_q4k, dw_q6k, dw_q2, qw, &beta_name, heads, h)?;
            }
            Self::try_upload_proj_std(matmul, dw, dw_q4k, dw_q6k, dw_q2, qw, &out_proj_name, h, dn_dim)?;

            // Every projection must have landed (a missing one means the
            // host bridge is the only correct path).
            let mut ok = has_in_proj || has_qkv;
            if has_in_proj {
                ok = ok && landed(dw, dw_q4k, dw_q6k, dw_q2, &in_proj_name);
            } else {
                ok = ok && landed(dw, dw_q4k, dw_q6k, dw_q2, &qkv_name) && landed(dw, dw_q4k, dw_q6k, dw_q2, &gate_name);
            }
            if !has_ba {
                ok = ok && landed(dw, dw_q4k, dw_q6k, dw_q2, &alpha_name) && landed(dw, dw_q4k, dw_q6k, dw_q2, &beta_name);
            } else {
                ok = ok && landed(dw, dw_q4k, dw_q6k, dw_q2, &ba_name);
            }
            ok = ok && landed(dw, dw_q4k, dw_q6k, dw_q2, &out_proj_name);
            if !ok {
                return Ok(None);
            }

            geom.push(GdnLayerGeom {
                has_in_proj,
                has_ba,
                qkv_cols,
                key_dim,
                conv_dim,
                kernel_size: ks,
            });
            dn_layers += 1;
        }
        if dn_layers == 0 {
            return Ok(None);
        }

        let state_n = heads * hd * hd;
        let hist_n: Vec<usize> = geom
            .iter()
            .map(|g| (g.kernel_size - 1) * g.conv_dim)
            .collect();
        let zeros = |n: usize| -> Result<Tensor<f32>, tempura_kernels::KernelError> {
            Ok(api::zeros::<f32>(&[n])
                .sync_on(stream)
                .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?)
        };
        // The v-head permutation geometry (None => identity).
        let v_perm = qw
            .hadamard
            .as_ref()
            .and_then(|rt| rt.gdn_v_grouped)
            .map(|(_hd, nk, rep)| (nk, rep))
            .unwrap_or((heads, 1));
        if v_perm.0 * v_perm.1 != heads {
            // The permutation would not be a bijection over dn_dim --
            // geometry this path does not model; the host bridge covers.
            return Ok(None);
        }
        eprintln!(
            "[gdn-gpu] {dn_layers} DeltaNet layers on GPU (heads={heads}, hd={hd}, v_perm nk={} rep={})",
            v_perm.0, v_perm.1
        );
        Ok(Some(GdnGpuState {
            dn: tempura_kernels::cutile_deltanet::CutileDeltaNet::new(),
            geom,
            v_perm,
            state: (0..dn_layers)
                .map(|_| zeros(state_n).map(Some))
                .collect::<Result<Vec<_>, _>>()?,
            hist: (0..dn_layers)
                .map(|i| {
                    Ok([
                        Some(zeros(hist_n[i])?),
                        Some(zeros(hist_n[i])?),
                    ])
                })
                .collect::<Result<Vec<_>, _>>()?,
            hist_cur: vec![0; dn_layers],
            state_n,
            hist_n,
            small,
        }))
    }

    /// Upload the qwen35-family ATTENTION weight set for the hybrid GPU
    /// path (the attention arm of forward_hybrid; the host bridge in
    /// deltanet_host.rs remains the TEMPURA_NO_ATTN_GPU=1 fallback).
    ///
    /// Projections through the f32-dequant `maybe_upload` (the packed GPU
    /// Q2 kernels parse the dropped gen-1 PrismML layout), the per-head
    /// q/k norms through `upload_norm_weight`, the QKV biases into
    /// `qkv_biases` at their ACTUAL widths (the fused q_proj bias is
    /// 2*q_dim wide). Returns None on any missing piece -- the host bridge
    /// covers.
    fn upload_hybrid_attn(
        matmul: &CutileMatMul,
        qw: &QuantizedWeights,
        config: &ModelConfig,
        dw: &mut HashMap<String, DeviceWeight>,
        nw: &mut HashMap<String, Arc<Tensor<f32>>>,
        qkv_biases: &mut HashMap<String, Arc<Tensor<f32>>>,
    ) -> Result<Option<HybridAttnState>, tempura_kernels::KernelError> {
        let stream = matmul.stream();
        use tempura_kernels::quantized::{Q2_0_BLOCK_BYTES, Q2_0_BLOCK_SIZE};
        let h = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads;
        let head_dim = config.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        if !head_dim.is_power_of_two() || n_heads == 0 || n_kv_heads == 0 {
            // The cutile tile dims ([head_dim] partitions) must be powers
            // of two.
            return Ok(None);
        }
        // Partial rope (IMROPE): rope_dim must be an even pow2 dividing
        // head_dim (the [rope_dim/2] partition).
        let rope_dim = config.rope_dim.unwrap_or(head_dim);
        if rope_dim != head_dim
            && (rope_dim % 2 != 0 || !rope_dim.is_power_of_two() || head_dim % rope_dim != 0)
        {
            return Ok(None);
        }
        let kinds = config.layer_kinds.as_ref().unwrap();

        let proj_cols = |name: &str| -> Option<usize> {
            if let Some(c) = qw.typed_out_cols(name, h) {
                return Some(c);
            }
            let qb = qw.get_q2(name).map(|w| w.len()).unwrap_or(0);
            if qb > 0 {
                return Some(qb / Q2_0_BLOCK_BYTES * Q2_0_BLOCK_SIZE / h);
            }
            qw.get_f32(name).map(|w| w.len() / h)
        };

        let mut q_cols = Vec::new();
        let mut attn_layers = 0usize;
        for (layer, kind) in kinds.iter().enumerate() {
            if *kind != crate::config::LayerKind::Attention {
                continue;
            }
            let p = format!("model.layers.{layer}");
            let q_name = format!("{p}.self_attn.q_proj.weight");
            let k_name = format!("{p}.self_attn.k_proj.weight");
            let v_name = format!("{p}.self_attn.v_proj.weight");
            let o_name = format!("{p}.self_attn.o_proj.weight");

            // Fused Q+sigmoid-gate width detection (the host bridge's
            // logic): per-head [q | gate] => 2*q_dim.
            let qc = match proj_cols(&q_name) {
                Some(c) => c,
                None => return Ok(None),
            };
            if qc != q_dim && qc != 2 * q_dim {
                return Ok(None);
            }
            Self::maybe_upload(matmul, dw, qw, &q_name, qc, h)?;
            Self::maybe_upload(matmul, dw, qw, &k_name, kv_dim, h)?;
            Self::maybe_upload(matmul, dw, qw, &v_name, kv_dim, h)?;
            Self::maybe_upload(matmul, dw, qw, &o_name, h, q_dim)?;
            let ok = dw.contains_key(&q_name)
                && dw.contains_key(&k_name)
                && dw.contains_key(&v_name)
                && dw.contains_key(&o_name);
            if !ok {
                return Ok(None);
            }

            // Per-head QK-norm weights (qwen35 attention always carries
            // them; a missing one declines to the host bridge).
            for (suffix, dim) in [("q_norm", head_dim), ("k_norm", head_dim)] {
                let name = format!("{p}.self_attn.{suffix}.weight");
                match Self::dequantize(qw, &name, dim) {
                    Some(w) => {
                        Self::upload_norm_weight(stream, nw, &name, &w, dim, dim)?;
                    }
                    None => return Ok(None),
                }
            }
            // Optional qwen35 attn sub-norm over the attention output.
            let sub_name = format!("{p}.self_attn.attn_sub_norm.weight");
            if let Some(w) = Self::dequantize(qw, &sub_name, q_dim) {
                let q_pad = next_pow2(q_dim.div_ceil(BK) * BK);
                Self::upload_norm_weight(stream, nw, &sub_name, &w, q_dim, q_pad)?;
            }
            // QKV biases. NOTE the q bias semantics match the CPU forward
            // reference exactly (forward_quantized): the first q_dim
            // entries are added to the SPLIT q (split-layout indexing of
            // the fused bias vector) and the gate half gets NO bias. Real
            // Bonsai models carry no attention biases, so this only
            // matters for reference-matching on synthetic configs -- the
            // upload truncates the fused bias to its first q_dim entries
            // and the forward applies it post-split.
            for (proj, dim) in [("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
                let name = format!("{p}.self_attn.{proj}.bias");
                if let Some(b) = qw.get_f32(&name) {
                    if b.len() >= dim {
                        let tensor: Arc<Tensor<f32>> =
                            api::copy_host_vec_to_device(&Arc::new(b[..dim].to_vec()))
                                .sync_on(stream)
                                .map_err(|e| {
                                    tempura_kernels::KernelError::InvalidConfig(e.to_string())
                                })?
                                .into();
                        qkv_biases.insert(name, tensor);
                    }
                }
            }
            q_cols.push(qc);
            attn_layers += 1;
        }
        if attn_layers == 0 {
            return Ok(None);
        }
        eprintln!(
            "[hybrid-attn-gpu] {attn_layers} attention layers on GPU (heads={n_heads}, \
             kv_heads={n_kv_heads}, hd={head_dim}, rope_dim={rope_dim}, fused_q={})",
            q_cols.iter().any(|&c| c == 2 * q_dim)
        );
        let q_bias_zeros: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(vec![
            0.0f32;
            n_heads * head_dim
        ]))
        .sync_on(stream)
        .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
        .into();
        Ok(Some(HybridAttnState {
            q_cols,
            q_bias_zeros,
            rope_q: RefCell::new(RopeScratch::new(stream, 1, head_dim)?),
            rope_k: RefCell::new(RopeScratch::new(stream, 1, head_dim)?),
            qnorm: RefCell::new(RmsnormScratch::new(stream, 1, head_dim)?),
            knorm: RefCell::new(RmsnormScratch::new(stream, 1, head_dim)?),
            qgate_q: RefCell::new(None),
            qgate_g: RefCell::new(None),
            sigmoid_out: RefCell::new(None),
        }))
    }

    /// Pre-compile all cuTile GEMM kernel specializations by firing a dummy `m=1`
    /// device-to-device call for each distinct matrix shape used by this model.
    ///
    /// cuTile JIT-compiles and caches PTX specializations the first time a given
    /// (M, N, K, BM, BN, BK) tile tuple is seen.  Calling this once after weight
    /// upload means the first real decode token pays zero JIT cost.
    ///
    /// Only layer 0 weights are exercised -- all layers share the same shapes.
    fn warmup_gemms(&self) {
        // Gemma-4: per-layer shapes (dual head dims, per-layer FFN widths)
        // do not fit the fixed dummy activations here -- skip; the eager
        // forward JIT-compiles on first use (one slow first chunk).
        if self.config.gemma4.is_some() || self.config.mla.is_some() {
            return;
        }
        let dummy_h = self.to_device(&vec![0.0f32; self.h_pad], 1, self.h_pad);
        let dummy_q = self.to_device(&vec![0.0f32; self.q_pad], 1, self.q_pad);
        let dummy_inter = self.to_device(&vec![0.0f32; self.inter_pad], 1, self.inter_pad);

        // Use gemm_d2d_slot for m=1 so the coalesced GEMV path gets compiled.
        // gemm_d2d uses the tiled GEMM and would not trigger cutile_gemv_coalesced.
        let _ = self.gemm_d2d_slot(
            &dummy_h,
            "model.layers.0.self_attn.q_proj.weight",
            1,
            SLOT_Q,
        );
        let _ = self.gemm_d2d_slot(
            &dummy_h,
            "model.layers.0.self_attn.k_proj.weight",
            1,
            SLOT_K,
        );
        let _ = self.gemm_d2d_slot(
            &dummy_h,
            "model.layers.0.self_attn.v_proj.weight",
            1,
            SLOT_V,
        );
        let _ = self.gemm_d2d_slot(
            &dummy_q,
            "model.layers.0.self_attn.o_proj.weight",
            1,
            SLOT_O,
        );
        let _ = self.gemm_d2d_slot(
            &dummy_h,
            "model.layers.0.mlp.gate_proj.weight",
            1,
            SLOT_GATE,
        );
        let _ = self.gemm_d2d_slot(&dummy_h, "model.layers.0.mlp.up_proj.weight", 1, SLOT_UP);
        let _ = self.gemm_d2d_slot(
            &dummy_inter,
            "model.layers.0.mlp.down_proj.weight",
            1,
            SLOT_DOWN,
        );
        let _ = self.lm_head_gemm(&dummy_h, 1, SLOT_LOGITS);

        // Also warm up the m>1 prefill path (tiled GEMM) for a representative batch.
        let dummy_h_128 = self.to_device(&vec![0.0f32; 128 * self.h_pad], 128, self.h_pad);
        let _ = self.gemm_d2d(&dummy_h_128, "model.layers.0.self_attn.q_proj.weight", 128);
        let _ = self.gemm_d2d(&dummy_h_128, "model.layers.0.mlp.gate_proj.weight", 128);

        // Warm up the QKV bias kernel for every distinct bias width
        // (Qwen2/Phi families): the decode CUDA graph captures on the FIRST
        // decode step, and a cuTile JIT compilation inside capture is illegal.
        if !self.qkv_biases.is_empty() {
            let stream = self.matmul.stream();
            for bias in self.qkv_biases.values() {
                let cols = bias.size();
                if cols == 0 {
                    continue;
                }
                let b = (cols & cols.wrapping_neg()).min(512);
                let tpr = cols / b;
                let dummy: Arc<Tensor<f32>> = Arc::new(
                    api::zeros::<f32>(&[cols])
                        .sync_on(stream)
                        .expect("warmup: bias dummy alloc failed"),
                );
                let dummy_tensor =
                    Arc::try_unwrap(dummy).expect("warmup dummy uniquely owned");
                let part = dummy_tensor.partition([b]);
                let (part, _) = unsafe {
                    tempura_kernels::cutile_elementwise::kernels::cutile_bias_add_rows_tiled(
                        part,
                        bias.clone(),
                    )
                    .generics(vec![b.to_string(), tpr.to_string()])
                    .async_on(stream)
                    .expect("warmup: bias kernel launch failed")
                };
                let _ = part.unpartition();
            }
            let _ = stream.synchronize();
        }

        // Warm up the tiled rope kernel for non-pow2 head dims (Phi-3.5:
        // head_dim 96): same capture-time JIT constraint as the bias kernel
        // above -- the decode graph's rope launch must not compile inside
        // capture.
        if let Some((b, tph)) =
            tempura_kernels::cutile_rope::CutileRoPE::tile_geometry(self.config.head_dim)
        {
            let stream = self.matmul.stream();
            let half = self.config.head_dim / 2;
            let mk = |n: usize| -> Arc<Tensor<f32>> {
                Arc::new(
                    api::zeros::<f32>(&[n])
                        .sync_on(stream)
                        .expect("warmup: rope dummy alloc failed"),
                )
            };
            let dummy_x = mk(self.config.head_dim);
            let dummy_cs = mk(half);
            let z_tensor = Arc::try_unwrap(mk(self.config.head_dim))
                .expect("warmup rope z uniquely owned");
            let (z_out, _x, _c, _s, _pos) = unsafe {
                tempura_kernels::cutile_rope::kernels::cutile_rope_table_tiled(
                    z_tensor.partition([b]),
                    dummy_x,
                    dummy_cs.clone(),
                    dummy_cs,
                    0,
                )
                .generics(vec![b.to_string(), tph.to_string()])
                .async_on(stream)
                .expect("warmup: rope tiled kernel launch failed")
            };
            let _ = z_out.unpartition();
            let _ = stream.synchronize();
        }

        // GeGLU models (Gemma): pre-allocate the decode gelu scratch and
        // JIT the kernel -- the decode CUDA graph captures on the FIRST
        // decode step and gelu_mul_device_scratch would allocate + compile
        // inside capture (DriverError 900).
        if self.config.hidden_act == crate::config::HiddenAct::GeGLU {
            let stream = self.matmul.stream();
            let gate: Arc<Tensor<f32>> = Arc::new(
                api::zeros::<f32>(&[self.config.intermediate_size])
                    .sync_on(stream)
                    .expect("warmup: gelu dummy alloc failed"),
            );
            let out = self
                .cutile_elementwise
                .gelu_mul_device_scratch(
                    &gate,
                    &gate,
                    1,
                    self.config.intermediate_size,
                    &mut self.silu_out_scratch.borrow_mut(),
                    stream,
                )
                .expect("warmup: gelu kernel failed");
            let _ = out;
            let _ = stream.synchronize();
        }

        // Warm up the cuTile quantized GEMV FALLBACKS for every distinct
        // k_blocks actually present (one JIT specialization per K_BLOCKS
        // generic). On sm_120 the oxide PTX kernels shadow these paths, so
        // without this a latent cutile-side break (e.g. an
        // optimization_hints key upstream cutile rejects -- the vec_width
        // incident, 2026-11-10) only fires at first dispatch on a host
        // WITHOUT the oxide PTX. Failing here, at load time, is the
        // verification-first behavior. Each distinct k_blocks launches with
        // a weight tensor that actually has that k_blocks (a mismatched
        // pair would read past the packed buffer).
        {
            use tempura_kernels::cutile_quantized_gemm::{Q2_0_QK, Q6K_QK};
            let stream = self.matmul.stream();
            let mk_x = |k: usize| -> Arc<Tensor<f32>> {
                Arc::new(
                    api::zeros::<f32>(&[next_pow2(k)])
                        .sync_on(stream)
                        .expect("warmup: quant GEMV dummy alloc failed"),
                )
            };
            let mut warmed: std::collections::HashSet<usize> = Default::default();
            for w in self.device_weights_q4k.values() {
                if warmed.insert(w.k_blocks) {
                    // The cuTile fallback kernel consumes ONLY the repacked
                    // 42-u32 format.  Raw-GGUF 36-u32 weights (chosen when
                    // the oxide kernel's uses_raw_gguf is set) make it index
                    // past the tensor (compute-sanitizer 2026-11-12; the
                    // crash surfaced as DriverError 719 when cuda-oxide
                    // a0a4dc78a began trapping partition OOB) -- and the
                    // dispatch path never uses the fallback for those
                    // weights anyway (gemm_q4k_d2d prefers oxide).  Warm
                    // only the format the kernel can actually consume.
                    if w.uses_raw_gguf {
                        continue;
                    }
                    let x = mk_x(w.k_blocks * Q4K_BLOCK_SIZE);
                    if let Err(e) = self.q4k_gemv.forward_d2d(&x, &w.tensor, w.n, w.k_blocks) {
                        panic!("warmup: cuTile Q4K GEMV (k_blocks={}) failed: {e} -- this \
                                fallback path is broken for this model and would fail at \
                                first dispatch on hosts without the oxide PTX", w.k_blocks);
                    }
                }
            }
            warmed.clear();
            for w in self.device_weights_q6k.values() {
                if warmed.insert(w.k_blocks) {
                    let x = mk_x(w.k_blocks * Q6K_QK);
                    self.q6k_gemv
                        .forward_d2d(&x, &w.tensor, w.n, w.k_blocks)
                        .unwrap_or_else(|e| {
                            panic!("warmup: cuTile Q6K GEMV (k_blocks={}) failed: {e} -- this \
                                    fallback path is broken for this model and would fail at \
                                    first dispatch on hosts without the oxide PTX", w.k_blocks)
                        });
                }
            }
            warmed.clear();
            for w in self.device_weights_q2.values() {
                if warmed.insert(w.k_blocks) {
                    let x = mk_x(w.k_blocks * Q2_0_QK);
                    self.q2_gemv
                        .forward_d2d(&x, &w.tensor, w.n, w.k_blocks)
                        .unwrap_or_else(|e| {
                            panic!("warmup: cuTile Q2_0 GEMV (k_blocks={}) failed: {e} -- this \
                                    fallback path is broken for this model and would fail at \
                                    first dispatch on hosts without the oxide PTX", w.k_blocks)
                        });
                }
            }
            let _ = stream.synchronize();
        }
    }

    // -- constructors ----------------------------------------------------------

    /// Dequantize all projection weights from `qw` and upload them to the GPU.
    ///
    /// Calling this once at model-load time eliminates repeated host->device weight
    /// transfers during inference.  RMSNorm weights are also pre-uploaded as 1-D
    /// device tensors so that `forward_device` never copies them per-token.
    pub fn from_quantized(
        qw: &mut QuantizedWeights,
        config: &ModelConfig,
    ) -> Result<Self, tempura_kernels::KernelError> {
        let matmul = CutileMatMul::new()?;
        let flash_attn = CutileFlashAttention::new()?;
        // Gemma-2 attention logit softcapping (every flash/decode launch
        // inherits it; the oxide PTX decode-attn cannot -- gated off below).
        // TEMPURA_NO_ATTN_SOFTCAP=1 bisects the GPU softcap off.
        let mut flash_attn = flash_attn;
        flash_attn.set_attn_softcap(
            config
                .attn_logit_softcapping
                .filter(|_| std::env::var("TEMPURA_NO_ATTN_SOFTCAP").is_err()),
        );
        // Load oxide Q4K kernel BEFORE weight upload so uses_raw_gguf can guide the format choice.
        let oxide_q4k_gemv_early = OxideQ4kGemv::try_load(matmul.stream().clone());
        let upload_raw_q4k = oxide_q4k_gemv_early
            .as_ref()
            .map(|o| o.uses_raw_gguf)
            .unwrap_or(false);
        let mut dw: HashMap<String, DeviceWeight> = HashMap::new();
        let mut dw_q4k: HashMap<String, DeviceWeightQ4K> = HashMap::new();
        let mut dw_q2: HashMap<String, DeviceWeightQ2> = HashMap::new();
        let mut dw_q6k: HashMap<String, DeviceWeightQ6K> = HashMap::new();
        let mut dw_mxfp4_tiled: HashMap<String, DeviceWeightMxfp4Tiled> = HashMap::new();
        let mut nw: HashMap<String, Arc<Tensor<f32>>> = HashMap::new();
        let mut qkv_biases: HashMap<String, Arc<Tensor<f32>>> = HashMap::new();

        let h = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads;
        let head_dim = config.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = config.intermediate_size;
        let vocab = config.vocab_size;

        // Norm-rope (adjacent-pair) GGUFs store Q/K rows in interleaved
        // order; the GPU rope kernels pair contiguous per-head halves.
        // Permute each head's rows (even -> first half, odd -> second) so
        // the existing kernels apply the adjacent-pair rotation. CPU-side
        // weights are a separate QuantizedWeights and are NOT touched.
        // MLA (deepseek2): NO split-half permutation -- the MLA rope is
        // true Norm-mode (adjacent pairs) over the compact rope portion
        // (forward_device_scratch_custom), and head_dim here is the
        // latent cache width (576), not a q/k head dim -- permuting with
        // it would scramble the q rows.
        if config.rope_type == crate::config::RopeType::Norm && config.mla.is_none() {
            for layer in 0..config.num_layers {
                let p = format!("model.layers.{layer}");
                qw.permute_qk_rows_split_half(
                    &format!("{p}.self_attn.q_proj.weight"),
                    q_dim,
                    h,
                    head_dim,
                );
                qw.permute_qk_rows_split_half(
                    &format!("{p}.self_attn.k_proj.weight"),
                    kv_dim,
                    h,
                    head_dim,
                );
            }
        }

        // MLA (deepseek2): the KV pool row is the POW2-PADDED latent row
        // (the paged flash-attention tiles must be pow2; 576 -> 1024 on
        // V2-Lite) and the attention output width is n_heads * q_head_dim
        // (not the generic n_heads * head_dim -- head_dim here is the
        // latent cache_dim).
        let (q_dim, kv_dim) = if let Some(mlax) = &config.mla {
            let mut pool = 1usize;
            while pool < mlax.cache_dim() {
                pool *= 2;
            }
            (n_heads * mlax.q_head_dim, pool)
        } else {
            (q_dim, kv_dim)
        };

        let h_pad = next_pow2(h.div_ceil(BK) * BK);
        let q_pad = next_pow2(q_dim.div_ceil(BK) * BK);
        let inter_pad = next_pow2(inter.div_ceil(BK) * BK);

        // Per-projection upload priority: Q4_K -> Q6_K -> Q2_0 -> f32 dequant.
        // Use raw GGUF 36-u32 format if the v3r kernel supports it.
        // (Hoisted out of the layer loop so lm_head can use the same chain.)
        let mut try_proj = |name: String, n: usize, k: usize| {
            (|| -> Result<(), tempura_kernels::KernelError> {
                let uploaded_q4k = if upload_raw_q4k {
                    Self::maybe_upload_q4k_raw(matmul.stream(), &mut dw_q4k, qw, &name, n, k)?
                } else {
                    Self::maybe_upload_q4k(matmul.stream(), &mut dw_q4k, qw, &name, n, k)?
                };
                if uploaded_q4k {
                    return Ok(());
                }
                let uploaded_q6k =
                    Self::maybe_upload_q6k(matmul.stream(), &mut dw_q6k, qw, &name, n, k)?;
                if uploaded_q6k {
                    return Ok(());
                }
                let uploaded_q2 =
                    Self::maybe_upload_q2(matmul.stream(), &mut dw_q2, qw, &name, n, k)?;
                if !uploaded_q2 {
                    Self::maybe_upload(&matmul, &mut dw, qw, &name, n, k)?;
                }
                Ok(())
            })()
        };

        // lm_head [vocab, h] -- same quant priority as the layer projections.
        // Q4_K_M quantizes output.weight to Q6_K (435MB packed vs 2.1GB
        // dequantized f32): keeping it packed makes the m=1 decode GEMV read
        // the packed form instead of 2.1GB of f32 every token (~21% of ITL,
        // nsys 2026-10-29) and saves ~1.6GB VRAM. Unquantized heads keep the
        // f32 dequant path.
        try_proj("lm_head.weight".to_string(), vocab, h)?;

        // TEMPURA_NO_MXFP4=1 skips MXFP4 tiling of the Q4K/BF16 projections so
        // the batch decode graph dispatches the original Q4K/Q6K GEMV kernels
        // instead of the MXFP4 tensor-core path -- numerical bisect switch for
        // the batch pipeline (TEMPURA_NO_OXIDE_ATTN pattern). The tiled map
        // stays empty and every dispatch site falls back naturally.
        let mxfp4_tiling_disabled = std::env::var("TEMPURA_NO_MXFP4")
            .map(|v| v == "1")
            .unwrap_or(false);
        if mxfp4_tiling_disabled {
            eprintln!("[mxfp4] tiled upload disabled (TEMPURA_NO_MXFP4=1)");
        }

        // -- Gemma-4 upload: per-layer shapes + the PLE/extra-norm set ----
        // Every projection carries its own (n, k) -- dual head dims
        // (SWA/FULL), per-layer FFN widths, KV-shared layers carry no K/V --
        // and the norm set grows q/k head-norms, the PLE block, and the
        // V-norm ones weights. No MXFP4 tiling (the correctness-first
        // route; the exact prefill GEMMs stay Q4K/Q6K).
        // Full-blob f32 uploads for the batched MLA absorb/v_b kernels
        // (collected in the MLA upload branch, applied to MlaGpuState
        // after the state is built).
        let mut mla_blobs: Vec<(u8, String, Vec<f32>)> = Vec::new();
        if let Some(g4x) = config.gemma4.clone() {
            let ones = |n: usize| vec![1.0f32; n];
            for layer in 0..config.num_layers {
                let p = format!("model.layers.{layer}");
                let hd = config.layer_head_dim(layer);
                let q_dim_l = n_heads * hd;
                let kv_dim_l = n_kv_heads * hd;
                let inter_l = config.layer_ffn_size(layer);

                try_proj(format!("{p}.self_attn.q_proj.weight"), q_dim_l, h)?;
                try_proj(format!("{p}.self_attn.o_proj.weight"), h, q_dim_l)?;
                if config.layer_has_own_kv(layer) {
                    try_proj(format!("{p}.self_attn.k_proj.weight"), kv_dim_l, h)?;
                    try_proj(format!("{p}.self_attn.v_proj.weight"), kv_dim_l, h)?;
                }
                try_proj(format!("{p}.mlp.gate_proj.weight"), inter_l, h)?;
                try_proj(format!("{p}.mlp.up_proj.weight"), inter_l, h)?;
                try_proj(format!("{p}.mlp.down_proj.weight"), h, inter_l)?;
                if g4x.ple_dim > 0 {
                    try_proj(format!("{p}.ple.inp_gate.weight"), g4x.ple_dim, h)?;
                    try_proj(format!("{p}.ple.proj.weight"), h, g4x.ple_dim)?;
                }

                // Norm weights: h-wide norms padded to h_pad; q/k head
                // norms kept at their exact head dim (the per-head block
                // rmsnorm partitions by it).
                for (suffix, len, pad) in [
                    ("input_layernorm", h, h_pad),
                    ("post_attention_layernorm", h, h_pad),
                    ("self_attn.post_attention_norm", h, h_pad),
                    ("mlp.post_ffw_norm", h, h_pad),
                    ("ple.post_norm", h, h_pad),
                    ("self_attn.q_norm", hd, hd),
                    ("self_attn.k_norm", hd, hd),
                ] {
                    let name = format!("{p}.{suffix}.weight");
                    if let Some(w) = qw.get_f32(&name) {
                        Self::upload_norm_weight(
                            matmul.stream(),
                            &mut nw,
                            &name,
                            w,
                            len,
                            pad,
                        )?;
                    }
                }
            }
            if g4x.ple_dim > 0 {
                let ple_total = g4x.ple_dim * config.num_layers;
                try_proj("model.per_layer_model_proj.weight".to_string(), ple_total, h)?;
                // The PLE projection norm, with the CPU path's folded
                // 1/sqrt(2) constant premultiplied into the weights (the
                // GPU block-rmsnorm applies x*inv*w).
                if let Some(w) = qw.get_f32("model.per_layer_proj_norm.weight") {
                    let folded: Vec<f32> =
                        w.iter().map(|v| v * std::f32::consts::FRAC_1_SQRT_2).collect();
                    Self::upload_norm_weight(
                        matmul.stream(),
                        &mut nw,
                        "model.per_layer_proj_norm.weight",
                        &folded,
                        g4x.ple_dim,
                        g4x.ple_dim,
                    )?;
                }
                // V head-norm is UNWEIGHTED (llama.cpp ggml_rms_norm over
                // the head dim) -- ones vectors per head-dim class.
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    "g4.vnorm_ones_swa",
                    &ones(g4x.head_dim_swa),
                    g4x.head_dim_swa,
                    g4x.head_dim_swa,
                )?;
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    "g4.vnorm_ones_full",
                    &ones(g4x.head_dim_full),
                    g4x.head_dim_full,
                    g4x.head_dim_full,
                )?;
            }
        } else if let Some(mlax) = config.mla.clone() {
            // -- DeepSeek/MLA upload: per-layer MLA names, per-head k_b/v_b,
            //    the MoE expert/shared sets, and the Q8_0 down-projections
            //    re-encoded as Q6K with zero-padded K (no GPU format takes
            //    k=1408 natively).  No MXFP4 tiling (correctness-first).
            //
            //    try_proj mutably borrows the upload maps for the whole
            //    layer loop, so every non-try_proj upload (per-head f32
            //    k_b, native-Q4K v_b slices, requantized expert downs,
            //    routers) is COLLECTED here and applied after the loop.
            let ds = config.deepseek_moe;
            let kv_lora = mlax.kv_lora_rank;
            let nope_d = mlax.qk_nope_head_dim;
            let v_head_d = mlax.v_head_dim;
            let q_head_d = mlax.q_head_dim;
            let cache_d = mlax.cache_dim();
            let q_dim_m = n_heads * q_head_d;
            let vo_dim = n_heads * v_head_d;
            let e_inter = ds.map(|d| d.expert_intermediate_size).unwrap_or(0);
            let s_inter =
                ds.map(|d| d.n_shared_experts * d.expert_intermediate_size).unwrap_or(0);
            // Q6K-padded K for the expert down-projections (k=1408 ->
            // 1536 on V2-Lite: Q4K/Q6K blocks are 256-wide).
            let e_inter_q6k = e_inter.div_ceil(Q6K_QK) * Q6K_QK;

            let mut pend_f32: Vec<(String, Vec<f32>, usize, usize)> = Vec::new();
            let mut pend_q4k: Vec<(String, Vec<u8>, usize, usize)> = Vec::new();
            let mut pend_q6k: Vec<(String, Vec<f32>, usize, usize, usize)> = Vec::new();
            // Grouped-MoE blob views: (expert weight name, blob name,
            // expert index) -- applied after the blob uploads.
            let mut moe_blob_views: Vec<(String, String, usize)> = Vec::new();
            // Grouped Q6K down blobs (mla-fast4): (layer prefix, packed
            // u32 concat of all experts' requant-encoded downs).
            let mut moe_down_blob_layers: Vec<(String, Vec<u32>)> = Vec::new();

            for layer in 0..config.num_layers {
                let p = format!("model.layers.{layer}");
                let dense_layer = ds.is_none()
                    || layer < ds.unwrap().leading_dense_layers
                    || qw.get_f32(&format!("{p}.mlp.gate.weight")).is_none();

                // -- attention projections ------------------------------------
                if mlax.q_lora_rank > 0 {
                    try_proj(format!("{p}.self_attn.q_a_proj.weight"), mlax.q_lora_rank, h)?;
                    try_proj(
                        format!("{p}.self_attn.q_b_proj.weight"),
                        q_dim_m,
                        mlax.q_lora_rank,
                    )?;
                } else {
                    try_proj(format!("{p}.self_attn.q_proj.weight"), q_dim_m, h)?;
                }
                try_proj(format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), cache_d, h)?;
                try_proj(format!("{p}.self_attn.o_proj.weight"), h, vo_dim)?;

                // k_b per head: Q5_0 (ne0=nope is not QK4K-divisible) or
                // f32 -> f32 dequant, [kv_lora][nope] matmul_bt per head.
                let kb_name = format!("{p}.self_attn.k_b_proj.weight");
                let kb_f32: Option<Vec<f32>> = if let Some((dtype, bytes)) =
                    qw.get_typed(&kb_name)
                {
                    Some(tempura_kernels::ggml::dequantize::dequantize_to_f32(
                        dtype,
                        bytes,
                        n_heads * kv_lora * nope_d,
                    ))
                } else {
                    qw.get_f32(&kb_name).map(|w| w.to_vec())
                };
                match kb_f32 {
                    Some(w) => {
                        let hb = w.len() / n_heads;
                        for hd in 0..n_heads {
                            pend_f32.push((
                                format!("{kb_name}.h{hd}"),
                                w[hd * hb..(hd + 1) * hb].to_vec(),
                                kv_lora,
                                nope_d,
                            ));
                        }
                        // The whole-blob f32 twin for the batched absorb.
                        mla_blobs.push((0, kb_name.clone(), w));
                    }
                    None => {
                        return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                            "MLA upload: {kb_name} not found"
                        )));
                    }
                }

                // v_b per head: native Q4_K blob slices (per head
                // [v_head][kv_lora], k=kv_lora QK4K-divisible on
                // V2-Lite) when the blob is Q4K; f32 fallback otherwise.
                // The batched vproj kernel additionally gets the whole
                // f32-dequanted blob (typed registry, Q4K registry, or
                // native f32 -- whichever serves it).
                let vb_name = format!("{p}.self_attn.v_b_proj.weight");
                let vb_q4k = qw.get_q4k(&vb_name).map(|b| b.to_vec());
                let vb_f32: Option<Vec<f32>> =
                    if let Some((dtype, bytes)) = qw.get_typed(&vb_name) {
                        Some(tempura_kernels::ggml::dequantize::dequantize_to_f32(
                            dtype,
                            bytes,
                            n_heads * v_head_d * kv_lora,
                        ))
                    } else if let Some(bytes) = &vb_q4k {
                        Some(tempura_kernels::ggml::dequantize::dequantize_to_f32(
                            tempura_kernels::ggml::GgmlType::Q4K,
                            bytes,
                            n_heads * v_head_d * kv_lora,
                        ))
                    } else {
                        qw.get_f32(&vb_name).map(|w| w.to_vec())
                    };
                if let Some(bytes) = &vb_q4k {
                    let hb = bytes.len() / n_heads;
                    for hd in 0..n_heads {
                        pend_q4k.push((
                            format!("{vb_name}.h{hd}"),
                            bytes[hd * hb..(hd + 1) * hb].to_vec(),
                            v_head_d,
                            kv_lora,
                        ));
                    }
                } else if let Some(w) = &vb_f32 {
                    let hb = w.len() / n_heads;
                    for hd in 0..n_heads {
                        pend_f32.push((
                            format!("{vb_name}.h{hd}"),
                            w[hd * hb..(hd + 1) * hb].to_vec(),
                            v_head_d,
                            kv_lora,
                        ));
                    }
                }
                match vb_f32 {
                    Some(w) => mla_blobs.push((1, vb_name.clone(), w)),
                    None => {
                        return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                            "MLA upload: {vb_name} not found"
                        )));
                    }
                }

                // -- norms ------------------------------------------------------
                for (suffix, len, pad) in [
                    ("input_layernorm", h, h_pad),
                    ("post_attention_layernorm", h, h_pad),
                    ("self_attn.kv_a_layernorm", kv_lora, kv_lora),
                    (
                        "self_attn.q_a_layernorm",
                        mlax.q_lora_rank.max(1),
                        mlax.q_lora_rank.max(1),
                    ),
                ] {
                    let name = format!("{p}.{suffix}.weight");
                    if let Some(w) = qw.get_f32(&name) {
                        Self::upload_norm_weight(
                            matmul.stream(),
                            &mut nw,
                            &name,
                            w,
                            len,
                            pad,
                        )?;
                    }
                }

                // -- FFN --------------------------------------------------------
                if dense_layer {
                    try_proj(format!("{p}.mlp.gate_proj.weight"), inter, h)?;
                    try_proj(format!("{p}.mlp.up_proj.weight"), inter, h)?;
                    // down is Q8_0 (k=inter not QK4K-divisible on
                    // V2-Lite: 10944 % 256 != 0) -> f32 dequant.
                    let down = format!("{p}.mlp.down_proj.weight");
                    if qw.get_q4k(&down).is_none() {
                        let w: Option<Vec<f32>> =
                            if let Some((dtype, bytes)) = qw.get_typed(&down) {
                                Some(tempura_kernels::ggml::dequantize::dequantize_to_f32(
                                    dtype, bytes, h * inter,
                                ))
                            } else {
                                qw.get_f32(&down).map(|w| w.to_vec())
                            };
                        match w {
                            Some(w) => pend_f32.push((down, w, h, inter)),
                            None => {
                                return Err(tempura_kernels::KernelError::InvalidConfig(
                                    format!("MLA upload: {down} not found"),
                                ));
                            }
                        }
                    } else {
                        try_proj(down, h, inter)?;
                    }
                } else {
                    // router (f32) + experts + shared experts
                    let router = format!("{p}.mlp.gate.weight");
                    match qw.get_f32(&router) {
                        Some(w) => {
                            let n = w.len() / h;
                            pend_f32.push((router, w.to_vec(), n, h));
                        }
                        None => {
                            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                                "MLA upload: {router} not found"
                            )));
                        }
                    }
                    // Grouped-MoE decode blobs: the contiguous raw-Q4K
                    // concat of ALL experts' gate/up (uniform shapes) --
                    // the single-launch grouped kpar8 input
                    // (forward_mla_moe's decode arm).  When built, the
                    // per-expert gate/up DEVICE TENSORS ARE REPLACED by
                    // non-owning views into the blob (borrow_raw_parts)
                    // -- the blob substitutes the 64 uploads instead of
                    // duplicating them (~zero net VRAM; duplicating both
                    // OOM'd the 8-chunk ppl at chunk 3).
                    let blob_bytes_per_expert =
                        e_inter * (h / Q4K_BLOCK_SIZE) * Q4K_BLOCK_BYTES;
                    let moe_blob_ok = upload_raw_q4k
                        && e_inter > 0
                        && h % Q4K_BLOCK_SIZE == 0
                        && (0..config.n_experts).all(|e| {
                            qw.get_q4k(&format!("{p}.mlp.experts.{e}.gate_proj.weight"))
                                .map_or(false, |b| b.len() == blob_bytes_per_expert)
                                && qw.get_q4k(&format!("{p}.mlp.experts.{e}.up_proj.weight"))
                                    .map_or(false, |b| b.len() == blob_bytes_per_expert)
                        });
                    // Grouped Q6K DOWN blob (mla-fast4): when EVERY
                    // expert's down takes the requant path (no Q4K-native
                    // downs, k not Q6K-divisible), the SAME per-expert
                    // encoding is concatenated into ONE
                    // [n_experts, h, k_blocks, 53-u32] blob for the
                    // grouped q6k moe kernel; the per-expert entries
                    // become non-owning views (the prefill path is
                    // unchanged).
                    let moe_down_blob_ok = e_inter > 0
                        && e_inter % Q6K_QK != 0
                        && (0..config.n_experts).all(|e| {
                            qw.get_q4k(&format!("{p}.mlp.experts.{e}.down_proj.weight"))
                                .is_none()
                        });
                    let mut moe_blob_gate: Vec<u8> = Vec::new();
                    let mut moe_blob_up: Vec<u8> = Vec::new();
                    let mut moe_blob_down: Vec<u32> = Vec::new();
                    if moe_down_blob_ok {
                        moe_down_blob_layers.push((p.clone(), Vec::new()));
                    }
                    for e in 0..config.n_experts {
                        let ep = format!("{p}.mlp.experts.{e}");
                        if moe_blob_ok {
                            moe_blob_gate.extend_from_slice(
                                qw.get_q4k(&format!("{ep}.gate_proj.weight")).unwrap(),
                            );
                            moe_blob_up.extend_from_slice(
                                qw.get_q4k(&format!("{ep}.up_proj.weight")).unwrap(),
                            );
                        } else {
                            try_proj(format!("{ep}.gate_proj.weight"), e_inter, h)?;
                            try_proj(format!("{ep}.up_proj.weight"), e_inter, h)?;
                        }
                        // down: k=e_inter is not QK4K/Q6K-divisible on
                        // V2-Lite (1408) and the file stores Q8_0 (which
                        // the loader dequantizes to f32) -- no GPU weight
                        // format takes it, and a raw f32 upload would cost
                        // 16MB x 1664 experts = 26GB.  When k is not
                        // 256-divisible the weight is ALWAYS re-encoded
                        // as Q6K with zero-padded K (2.6MB per expert;
                        // the forward lets mla_gemm_in pad the
                        // activations to the stored width).  Native-Q4K
                        // blobs and 256-divisible f32 sources upload
                        // as-is.
                        let down = format!("{ep}.down_proj.weight");
                        if let Some(bytes) = qw.get_q4k(&down) {
                            let k_from_bytes =
                                bytes.len() / (h * Q4K_BLOCK_BYTES) * Q4K_BLOCK_SIZE;
                            pend_q4k.push((down, bytes.to_vec(), h, k_from_bytes));
                        } else {
                            let w: Option<Vec<f32>> =
                                if let Some((dtype, bytes)) = qw.get_typed(&down) {
                                    Some(tempura_kernels::ggml::dequantize::dequantize_to_f32(
                                        dtype,
                                        bytes,
                                        h * e_inter,
                                    ))
                                } else {
                                    qw.get_f32(&down).map(|w| w.to_vec())
                                };
                            match w {
                                Some(w) => {
                                    if e_inter % Q6K_QK == 0 {
                                        pend_f32.push((down, w, h, e_inter));
                                    } else if moe_down_blob_ok {
                                        // Same encoding as the per-expert
                                        // upload (encode_q6k_padded) --
                                        // the grouped blob's bytes are
                                        // IDENTICAL, so the per-slot math
                                        // is bit-identical either way.
                                        moe_blob_down.extend(Self::encode_q6k_padded(
                                            &w, h, e_inter, e_inter_q6k,
                                        )?);
                                    } else {
                                        pend_q6k.push((down, w, h, e_inter, e_inter_q6k));
                                    }
                                }
                                None => {
                                    return Err(tempura_kernels::KernelError::InvalidConfig(
                                        format!("MLA upload: {down} not found"),
                                    ));
                                }
                            }
                        }
                    }
                    if moe_blob_ok {
                        let n_blob = config.n_experts * e_inter;
                        // Deferred through pend_q4k: the try_proj closure
                        // still holds the dw_q4k borrow here.
                        pend_q4k.push((
                            format!("{p}.mlp.moe_blob.gate"),
                            moe_blob_gate,
                            n_blob,
                            h,
                        ));
                        pend_q4k.push((
                            format!("{p}.mlp.moe_blob.up"),
                            moe_blob_up,
                            n_blob,
                            h,
                        ));
                        for e in 0..config.n_experts {
                            let ep = format!("{p}.mlp.experts.{e}");
                            moe_blob_views.push((
                                format!("{ep}.gate_proj.weight"),
                                format!("{p}.mlp.moe_blob.gate"),
                                e,
                            ));
                            moe_blob_views.push((
                                format!("{ep}.up_proj.weight"),
                                format!("{p}.mlp.moe_blob.up"),
                                e,
                            ));
                        }
                    }
                    if moe_down_blob_ok {
                        debug_assert_eq!(
                            moe_blob_down.len(),
                            config.n_experts * h * (e_inter_q6k / Q6K_QK) * Q6K_PACKED_U32S
                        );
                        moe_down_blob_layers.last_mut().unwrap().1 = moe_blob_down;
                    }
                    if s_inter > 0 {
                        try_proj(
                            format!("{p}.mlp.shared_experts.gate_proj.weight"),
                            s_inter,
                            h,
                        )?;
                        try_proj(
                            format!("{p}.mlp.shared_experts.up_proj.weight"),
                            s_inter,
                            h,
                        )?;
                        try_proj(
                            format!("{p}.mlp.shared_experts.down_proj.weight"),
                            h,
                            s_inter,
                        )?;
                    }
                }
            }

            // Apply the collected direct uploads (the try_proj closure's
            // mutable borrows ended with the loop).
            for (name, w, n, k) in pend_f32 {
                Self::upload(&matmul, &mut dw, &name, &w, n, k)?;
            }
            for (name, bytes, n, k) in pend_q4k {
                Self::upload_q4k_bytes(
                    matmul.stream(),
                    &mut dw_q4k,
                    &name,
                    &bytes,
                    n,
                    k,
                    upload_raw_q4k,
                )?;
            }
            // Per-expert gate/up views into the grouped blobs: the expert
            // weights live ONCE, in the blob -- the per-expert entries are
            // non-owning alias tensors (read-only GEMV consumption; the
            // blob entry in the same map outlives them, and dropping a
            // borrowed tensor never frees the storage).
            for (wname, bname, e) in moe_blob_views {
                let blob = dw_q4k
                    .get(&bname)
                    .unwrap_or_else(|| panic!("MLA upload: blob {bname} missing"));
                let n_e = blob.n / config.n_experts;
                // 36 u32s per raw-GGUF Q4K block (Q4K_PACKED_U32S is the
                // 42-slot REPACKED format).
                let elems = n_e * blob.k_blocks * 36;
                let dptr = blob.tensor.device_pointer().cu_deviceptr()
                    + ((e * elems) as u64 * std::mem::size_of::<u32>() as u64);
                // SAFETY: the view aliases the blob's storage at a 4-byte
                // aligned offset (144 B per Q4K block); the blob tensor is
                // kept alive by the same dw_q4k map and the weights are
                // read-only on every consumption path.
                let view: Arc<Tensor<u32>> = unsafe {
                    Tensor::<u32>::borrow_raw_parts(
                        dptr,
                        blob.tensor.context().clone(),
                        vec![elems as i32],
                        vec![1],
                    )
                }
                .into();
                dw_q4k.insert(
                    wname,
                    DeviceWeightQ4K {
                        tensor: view,
                        n: n_e,
                        k_blocks: blob.k_blocks,
                        uses_raw_gguf: true,
                    },
                );
            }
            // Grouped Q6K down blobs (mla-fast4): ONE contiguous upload
            // per layer + non-owning per-expert views (the prefill
            // per-expert path dispatches by name onto the views, exactly
            // like the Q4K gate/up blobs; the bytes are the IDENTICAL
            // per-expert encoding, so per-slot math is bit-identical
            // either way).
            for (p, moe_blob_down) in moe_down_blob_layers {
                if moe_blob_down.is_empty() {
                    continue;
                }
                let dbn = format!("{p}.mlp.moe_blob.down");
                let kb = e_inter_q6k / Q6K_QK;
                let n_blob = config.n_experts * h;
                let tensor: Arc<Tensor<u32>> = api::copy_host_vec_to_device(&Arc::new(moe_blob_down))
                    .sync_on(matmul.stream())
                    .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
                    .reshape(&[n_blob * kb * Q6K_PACKED_U32S])
                    .map_err(|e| tempura_kernels::KernelError::InvalidConfig(e.to_string()))?
                    .into();
                if std::env::var("TEMPURA_DEBUG_UPLOAD").is_ok() {
                    eprintln!(
                        "[upload] q6k moe down blob {dbn}: experts={} n={h} k_store={e_inter_q6k} bytes={}",
                        config.n_experts,
                        n_blob * kb * Q6K_PACKED_U32S * 4
                    );
                }
                for e in 0..config.n_experts {
                    let dptr = tensor.device_pointer().cu_deviceptr()
                        + ((e * h * kb * Q6K_PACKED_U32S) as u64 * std::mem::size_of::<u32>() as u64);
                    // SAFETY: the view aliases the blob's storage at a
                    // 4-byte aligned offset (212 B per Q6K block); the
                    // blob tensor is kept alive by the same dw_q6k map
                    // and the weights are read-only on every path.
                    let view: Arc<Tensor<u32>> = unsafe {
                        Tensor::<u32>::borrow_raw_parts(
                            dptr,
                            tensor.context().clone(),
                            vec![(h * kb * Q6K_PACKED_U32S) as i32],
                            vec![1],
                        )
                    }
                    .into();
                    dw_q6k.insert(
                        format!("{p}.mlp.experts.{e}.down_proj.weight"),
                        DeviceWeightQ6K {
                            tensor: view,
                            n: h,
                            k_blocks: kb,
                        },
                    );
                }
                dw_q6k.insert(
                    dbn,
                    DeviceWeightQ6K {
                        tensor,
                        n: n_blob,
                        k_blocks: kb,
                    },
                );
            }
            for (name, w, n, k, k_store) in pend_q6k {
                Self::upload_q6k_requant_padded(
                    matmul.stream(),
                    &mut dw_q6k,
                    &name,
                    &w,
                    n,
                    k,
                    k_store,
                )?;
            }

            // Tied lm_head (no output.weight in the GGUF): upload the
            // embedding as the f32 lm_head -- the CPU path's tied
            // fallback.  Real deepseek GGUFs carry a quantized
            // output.weight (uploaded by the lm_head try_proj above), so
            // this only fires for synthetic/tied checkpoints.
            let lm_head_uploaded = dw.contains_key("lm_head.weight")
                || dw_q4k.contains_key("lm_head.weight")
                || dw_q6k.contains_key("lm_head.weight")
                || dw_q2.contains_key("lm_head.weight");
            if !lm_head_uploaded {
                if let Some(embed) = qw.get_f32("model.embed_tokens.weight") {
                    Self::upload(
                        &matmul,
                        &mut dw,
                        "lm_head.weight",
                        embed,
                        config.vocab_size,
                        h,
                    )?;
                }
            }
        } else
        // -- standard (Llama-shaped) upload loop -----------------------------
        {
        for layer in 0..config.num_layers {
            let p = format!("model.layers.{layer}");

            // Hybrid (v1): the attention sublayers run on the HOST — their
            // Q/K/V/O weights stay CPU/mmap-resident (NOT uploaded, NOT
            // freed; see the keep-list in CutileInferenceWrapper::
            // load_quantized). The GPU carries the FFNs + lm_head only.
            let attn_on_gpu = config.layer_kinds.is_none();

            // Q / K / V projections: [q_dim/kv_dim, h]
            if attn_on_gpu {
                try_proj(format!("{p}.self_attn.q_proj.weight"), q_dim, h)?;
                try_proj(format!("{p}.self_attn.k_proj.weight"), kv_dim, h)?;
                try_proj(format!("{p}.self_attn.v_proj.weight"), kv_dim, h)?;

                // O projection: [h, q_dim]
                try_proj(format!("{p}.self_attn.o_proj.weight"), h, q_dim)?;
            }

            // FFN projections: gate/up [inter, h], down [h, inter]
            try_proj(format!("{p}.mlp.gate_proj.weight"), inter, h)?;
            try_proj(format!("{p}.mlp.up_proj.weight"), inter, h)?;
            try_proj(format!("{p}.mlp.down_proj.weight"), h, inter)?;

            // MXFP4 tiled upload: dequant Q4K -> f32 -> MXFP4 tiled format for sm_120a.
            // Best-effort; silently skips if shape is incompatible or Q4K data absent.
            if !mxfp4_tiling_disabled {
                let mut mxfp4_candidates: Vec<(String, usize, usize)> = vec![
                    (format!("{p}.mlp.gate_proj.weight"), inter, h),
                    (format!("{p}.mlp.up_proj.weight"), inter, h),
                    (format!("{p}.mlp.down_proj.weight"), h, inter),
                ];
                if attn_on_gpu {
                    mxfp4_candidates.extend([
                        (format!("{p}.self_attn.q_proj.weight"), q_dim, h),
                        (format!("{p}.self_attn.k_proj.weight"), kv_dim, h),
                        (format!("{p}.self_attn.v_proj.weight"), kv_dim, h),
                        (format!("{p}.self_attn.o_proj.weight"), h, q_dim),
                    ]);
                }
                for (wname, n_dim, k_dim) in mxfp4_candidates {
                    // Try Q4K first (quantized GGUF), then BF16 (full-precision
                    // GGUF), then Q6K (lossy double-quantization -- see
                    // maybe_upload_mxfp4_tiled_from_q6k; Q4_K_M down_proj).
                    // Only one will succeed; the others return false without
                    // touching GPU state.
                    let q4k_ok = match Self::maybe_upload_mxfp4_tiled_from_q4k(
                        matmul.stream(),
                        &mut dw_mxfp4_tiled,
                        qw,
                        &wname,
                        n_dim,
                        k_dim,
                    ) {
                        Ok(ok) => ok,
                        Err(e) => {
                            eprintln!("[mxfp4] tiled q4k {wname}: {e}");
                            false
                        }
                    };
                    let mut uploaded = q4k_ok;
                    if !uploaded {
                        uploaded = match Self::maybe_upload_mxfp4_tiled_from_bf16(
                            matmul.stream(),
                            &mut dw_mxfp4_tiled,
                            qw,
                            &wname,
                            n_dim,
                            k_dim,
                        ) {
                            Ok(ok) => ok,
                            Err(e) => {
                                eprintln!("[mxfp4] tiled bf16 {wname}: {e}");
                                false
                            }
                        };
                    }
                    if !uploaded {
                        if let Err(e) = Self::maybe_upload_mxfp4_tiled_from_q6k(
                            matmul.stream(),
                            &mut dw_mxfp4_tiled,
                            qw,
                            &wname,
                            n_dim,
                            k_dim,
                        ) {
                            eprintln!("[mxfp4] tiled q6k {wname}: {e}");
                        }
                    }
                }
            }

            // RMSNorm weights -- pre-upload so forward_device never copies them per token.
            if let Some(w) = qw.get_f32(&format!("{p}.input_layernorm.weight")) {
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    &format!("{p}.input_layernorm.weight"),
                    w,
                    h,
                    h_pad,
                )?;
            }
            if let Some(w) = qw.get_f32(&format!("{p}.post_attention_layernorm.weight")) {
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    &format!("{p}.post_attention_layernorm.weight"),
                    w,
                    h,
                    h_pad,
                )?;
            }
            // Gemma-2 output norms (attn / FFN outputs before the residual
            // adds; GGUF post_attention_norm / post_ffw_norm).
            if let Some(w) = qw.get_f32(&format!("{p}.self_attn.post_attention_norm.weight")) {
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    &format!("{p}.self_attn.post_attention_norm.weight"),
                    w,
                    h,
                    h_pad,
                )?;
            }
            if let Some(w) = qw.get_f32(&format!("{p}.mlp.post_ffw_norm.weight")) {
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    &format!("{p}.mlp.post_ffw_norm.weight"),
                    w,
                    h,
                    h_pad,
                )?;
            }
        }
        } // end standard (non-gemma-4) upload

        // Final norm weight.
        if let Some(w) = qw.get_f32("model.norm.weight") {
            Self::upload_norm_weight(matmul.stream(), &mut nw, "model.norm.weight", w, h, h_pad)?;
        }

        // Hybrid GDN weight set for the GPU DeltaNet path (gdn-kernel
        // round): projections through the f32-dequant upload (the packed
        // GPU Q2 kernels parse the dropped gen-1 PrismML layout), small
        // tensors as raw device vectors. None on any missing piece -- the
        // validated host bridge covers it. TEMPURA_NO_GDN_GPU=1 bisects.
        let gdn_state: Option<GdnGpuState> = if config.layer_kinds.is_some()
            && std::env::var("TEMPURA_NO_GDN_GPU").as_deref() != Ok("1")
        {
            match Self::upload_gdn(&matmul, qw, config, &mut dw, &mut dw_q4k, &mut dw_q6k, &mut dw_q2) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("[gdn-gpu] upload failed, host bridge covers: {e}");
                    None
                }
            }
        } else {
            None
        };

        // Hybrid attention weight set (2026-11-30e): the qwen35 attention
        // sublayers on GPU; TEMPURA_NO_ATTN_GPU=1 bisects to the host
        // bridge. Uploads AFTER the standard loop's own bias pass (the
        // fused-q bias width only this path knows).
        let hybrid_attn_state: Option<HybridAttnState> = if config.layer_kinds.is_some()
            && std::env::var("TEMPURA_NO_ATTN_GPU").as_deref() != Ok("1")
        {
            match Self::upload_hybrid_attn(&matmul, qw, config, &mut dw, &mut nw, &mut qkv_biases)
            {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("[hybrid-attn-gpu] upload failed, host bridge covers: {e}");
                    None
                }
            }
        } else {
            None
        };

        // Attention QKV biases (Qwen2/Phi-family): upload un-padded -- the
        // bias add runs on the raw [q_dim]/[kv_dim] projection outputs,
        // before the q_pad padding for the O projection.
        for l in 0..config.num_layers {
            let p = format!("model.layers.{l}");
            for (proj, dim) in [("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
                let name = format!("{p}.self_attn.{proj}.bias");
                if let Some(b) = qw.get_f32(&name) {
                    if b.len() == dim {
                        let tensor: Arc<Tensor<f32>> =
                            api::copy_host_vec_to_device(&Arc::new(b.to_vec()))
                                .sync_on(matmul.stream())
                                .map_err(|e| {
                                    tempura_kernels::KernelError::InvalidConfig(e.to_string())
                                })?
                                .into();
                        qkv_biases.insert(name, tensor);
                    }
                }
            }
        }

        // lm_head MXFP4 tiling for the m>1 paths (prefill + batch-decode
        // logits, which run outside the decode graph): the m=1 decode keeps
        // the exact Q6K kpar GEMV; the tiled copy serves the batch GEMM
        // (435MB Q6K -> 109MB MXFP4 -- the f32 GEMM previously re-read
        // 2.1GB per prefill). Best-effort, same chain as the layer weights.
        if !mxfp4_tiling_disabled {
            let q4k_ok = match Self::maybe_upload_mxfp4_tiled_from_q4k(
                matmul.stream(),
                &mut dw_mxfp4_tiled,
                qw,
                "lm_head.weight",
                vocab,
                h,
            ) {
                Ok(ok) => ok,
                Err(e) => {
                    eprintln!("[mxfp4] tiled q4k lm_head: {e}");
                    false
                }
            };
            let mut uploaded = q4k_ok;
            if !uploaded {
                uploaded = match Self::maybe_upload_mxfp4_tiled_from_bf16(
                    matmul.stream(),
                    &mut dw_mxfp4_tiled,
                    qw,
                    "lm_head.weight",
                    vocab,
                    h,
                ) {
                    Ok(ok) => ok,
                    Err(e) => {
                        eprintln!("[mxfp4] tiled bf16 lm_head: {e}");
                        false
                    }
                };
            }
            if !uploaded {
                if let Err(e) = Self::maybe_upload_mxfp4_tiled_from_q6k(
                    matmul.stream(),
                    &mut dw_mxfp4_tiled,
                    qw,
                    "lm_head.weight",
                    vocab,
                    h,
                ) {
                    eprintln!("[mxfp4] tiled q6k lm_head: {e}");
                }
            }
        }

        let q4k_gemv = CutileQ4Gemv::from_stream(matmul.stream().clone());
        let q2_gemv = CutileQ2Gemv::from_stream(matmul.stream().clone());
        let q6k_gemv = CutileQ6kGemv::from_stream(matmul.stream().clone());
        let cutile_rmsnorm = CutileRmsNorm::new()?;
        let mut cutile_rope = CutileRoPE::new()?;
        let cutile_elementwise = CutileElementwise::new()?;

        // Attempt to load the oxide-compiled Q2_0, Q4_K, and Q6_K GEMV kernels.
        // NOTE on the oxide decode-attn + Gemma-2: the PTX kernel has no
        // attention-softcap support, but cutile_decode_attn (which does) is
        // BROKEN -- GPU decode corr 0.66 vs 0.9973 on the oxide kernel at
        // identical inputs (Gemma-2 3-token probe, 2026-11-10; every
        // previously validated model used the oxide kernel in the graph
        // path, so cutile_decode_attn was never exercised). The softcap is
        // inert at ppl context lengths (tempura CPU matched llama.cpp at
        // 1.0006x without it), so softcap models keep the oxide kernel.
        // Follow-ups: fix cutile_decode_attn; add softcap to the oxide PTX
        // for long contexts (scores exceed the 50 cap beyond ~4k ctx).
        let softcap_model = false;
        let oxide_q2_gemv = OxideQ2Gemv::try_load(matmul.stream().clone());
        let oxide_q4k_gemv = oxide_q4k_gemv_early; // reuse the early-loaded instance (upload format already matched)
        let oxide_q6k_gemv = OxideQ6kGemv::try_load(matmul.stream().clone());
        // Oxide decode attention (kv_len read from device pointer at execution time).
        // TEMPURA_NO_OXIDE_ATTN=1 disables the module (attention falls back to
        // cuTile flash-attn, SiLU to the cutile elementwise path) -- numerical
        // bisect switch for the decode pipeline.
        let oxide_decode_attn = if softcap_model {
            eprintln!("[cutile] oxide decode-attn disabled (attention softcapping -- PTX kernel has no softcap support)");
            None
        } else if std::env::var("TEMPURA_NO_OXIDE_ATTN")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            eprintln!("[cutile] oxide decode-attn disabled (TEMPURA_NO_OXIDE_ATTN=1)");
            None
        } else {
            match OxideDecodeAttn::new(matmul.stream().clone()) {
                Ok(oda) => {
                    eprintln!(
                        "[cutile] oxide decode-attn loaded (batch={}, splitk={})",
                        oda.has_batch(),
                        oda.has_splitk()
                    );
                    Some(oda)
                }
                Err(e) => {
                    eprintln!("[cutile] oxide decode-attn unavailable: {e}");
                    None
                }
            }
        };
        // Split-K decode attention scratch: one stable-address buffer for the
        // CUDA graph's lifetime (pointer baked in at capture, never reallocated).
        let attn_splitk_scratch = oxide_decode_attn
            .as_ref()
            .filter(|oda| oda.has_splitk())
            .map(|_| {
                Arc::new(
                    api::zeros::<f32>(&[OxideDecodeAttn::splitk_scratch_len(n_heads, head_dim)])
                        .sync_on(matmul.stream())
                        .expect("splitk attn scratch: device allocation failed"),
                )
            });
        // GPU greedy argmax (decode fast path) + its stable-address packed
        // output buffer (re-zeroed via cuMemsetD32Async before each launch).
        let (greedy_argmax, greedy_out) = {
            let ga =
                tempura_kernels::greedy_argmax::GreedyArgmax::try_load(matmul.stream().clone());
            let out = ga.as_ref().map(|_| {
                Arc::new(
                    api::zeros::<u32>(&[2])
                        .sync_on(matmul.stream())
                        .expect("greedy argmax out buffer alloc"),
                )
            });
            (ga, out)
        };
        let debug_nan_trace = std::env::var("TEMPURA_DEBUG_NAN").is_ok();
        let kv_scatter_write =
            KvScatterWrite::new().expect("KvScatterWrite: failed to load scatter-write PTX kernel");

        // Load MXFP4 tiled batch GEMM (sm_120a only, None on other hardware).
        let mxfp4_gemm = MxfpGemm::try_load(matmul.stream().clone());
        let mxfp4_count = dw_mxfp4_tiled.len();
        if mxfp4_count > 0 {
            eprintln!(
                "[mxfp4] {mxfp4_count} MXFP4 tiled weights ready; gemm={}",
                mxfp4_gemm.is_some()
            );
        }

        // Pre-allocate MXFP4 activation scratch for batch decode CUDA graph.
        // m_pad=16 always: max_batch_graph<=16 and (x+15)&!15 == 16 for all x in 1..=16.
        // Sized for max(h_pad64, inter_pad64) so one buffer covers h-width and inter-width
        // projections. Reused across layers (serial kernel launches in CUDA graph).
        let (mxfp4_batch_act_packed, mxfp4_batch_act_scales) =
            if mxfp4_gemm.is_some() && !dw_mxfp4_tiled.is_empty() {
                let m_pad = 16usize;
                let h_pad64 = (h + 63) & !63;
                let inter_pad64 = (inter + 63) & !63;
                let max_k = h_pad64.max(inter_pad64);
                let packed_sz = m_pad * max_k / 2;
                let scales_sz = (m_pad / 16) * (max_k / 32); // = max_k/32
                let alloc_u8 = |sz: usize| -> Arc<Tensor<u8>> {
                    Arc::new(
                        api::zeros::<u8>(&[sz])
                            .sync_on(matmul.stream())
                            .expect("mxfp4 batch act alloc"),
                    )
                };
                eprintln!(
                    "[mxfp4] batch act buffers: packed={packed_sz}B scales={scales_sz}B \
                     (m_pad={m_pad} max_k={max_k})"
                );
                (Some(alloc_u8(packed_sz)), Some(alloc_u8(scales_sz)))
            } else {
                (None, None)
            };

        let q4k_count = dw_q4k.len();
        let q6k_count = dw_q6k.len();
        let q2_count = dw_q2.len();
        let f32_count = dw.len();
        if q4k_count > 0 || q6k_count > 0 || q2_count > 0 {
            eprintln!(
                "[cutile] GPU-resident quantized: {q4k_count} Q4_K, {q6k_count} Q6_K, {q2_count} Q2_0, {f32_count} f32"
            );
        }

        // Pre-compute the full RoPE frequency table on the GPU once.
        // During decode, `forward_device_scratch` reads from this table by
        // position index -- zero H2D uploads per token (was 2 sync H2D per RoPE
        // call, 4 calls per layer x 28 layers = 112 sync_on per token).
        // mscale (llama.cpp attn_factor, Phi longrope 1.1902) multiplies the
        // tables and every cos/sin this struct computes -- matching the CPU
        // reference (kernels/src/rope.rs).
        cutile_rope.set_mscale(config.rope_attn_factor);
        // Full-context table: the KV page pool (p20 4b-2) lifts the GPU
        // context cap past the old 4096 -- positions >= the table max
        // read past the cos/sin table and produce garbage rotations
        // (found 2026-11-13: ppl 2716 at ctx 8192; prefill-half ended
        // exactly at position 4095).  Worst case ~67MB VRAM at 131k ctx.
        if config.mla.is_none() {
            cutile_rope.precompute_table(
                config.max_seq_len,
                head_dim,
                config.rope_theta,
                matmul.stream(),
            )?;
        }

        // Scratch for exactly one decode step (seq_len=1). Prefill uses its own
        // scratch pair (prefill_q/k_rope_scratch) that grows to the chunk size
        // via ensure_capacity -- never shared with the graph-captured decode
        // path, whose pointer-baked buffers must not move.
        // Use the shared matmul stream so RoPE scratch buffers are on the same stream
        // as all other GPU operations -- eliminates cross-stream synchronization overhead.
        let rope_cap = 1usize;
        let q_rope_scratch = RopeScratch::new(matmul.stream(), rope_cap * n_heads, head_dim)?;
        let k_rope_scratch = RopeScratch::new(matmul.stream(), rope_cap * n_kv_heads, head_dim)?;
        let prefill_q_rope_scratch =
            RopeScratch::new(matmul.stream(), rope_cap * n_heads, head_dim)?;
        let prefill_k_rope_scratch =
            RopeScratch::new(matmul.stream(), rope_cap * n_kv_heads, head_dim)?;
        let pre_attn_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let attn_post_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let ffn_post_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let prefill_attn_post_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let prefill_ffn_post_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let post_attn_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let final_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let prefill_pre_attn_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let prefill_post_attn_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let add_alloc = |n: usize| -> Option<Arc<Tensor<f32>>> {
            Some(Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(matmul.stream())
                    .expect("add_device scratch: device allocation failed"),
            ))
        };
        let post_attn_add_scratch = add_alloc(h_pad);
        let ffn_add_scratch = add_alloc(h_pad);
        // Attention output scratch: q_dim = n_heads x head_dim (seq_len=1, no padding).
        let attn_out_scratch = add_alloc(q_dim);
        // SiLU-mul output scratch: inter rounded up to next multiple of 256
        // (the SILU_B constant used inside silu_mul_device_scratch).
        const SILU_B: usize = 256;
        let silu_out_scratch = add_alloc(inter.div_ceil(SILU_B) * SILU_B);

        // Pre-allocate the zero-padded down-projection input scratch (only needed
        // when inter_pad != inter, e.g. Llama-3.1-8B inter=14336, inter_pad=16384).
        // Positions 0..inter are overwritten by D->D copy each layer; inter..inter_pad stay 0.
        let down_proj_pad_scratch = if inter_pad != inter {
            add_alloc(inter_pad)
        } else {
            None
        };

        // Pre-allocate the embedding input buffer for CUDA graph decode.
        let d_embed = Arc::new(
            api::zeros::<f32>(&[h_pad])
                .sync_on(matmul.stream())
                .expect("d_embed: device allocation failed"),
        );

        // Device-side decode scalars for single-capture CUDA graph (Opt 5).
        let d_kv_len = Arc::new(
            api::zeros::<f32>(&[1])
                .sync_on(matmul.stream())
                .expect("d_kv_len alloc failed"),
        );
        let kv_len_stage = std::cell::RefCell::new(vec![0.0f32]);
        let d_positions = Arc::new(
            api::zeros::<f32>(&[1])
                .sync_on(matmul.stream())
                .expect("d_positions alloc failed"),
        );
        let d_kv_write_offset = Arc::new(
            api::zeros::<i32>(&[1])
                .sync_on(matmul.stream())
                .expect("d_kv_write_offset alloc failed"),
        );
        // One-row cos/sin buffers for CUDA-graph-stable RoPE (gathered in-graph
        // by d2d_gather_row reading the position from d_positions).
        let rope_half = config.head_dim / 2;
        let d_rope_cos_row = Arc::new(
            api::zeros::<f32>(&[rope_half])
                .sync_on(matmul.stream())
                .expect("d_rope_cos_row alloc failed"),
        );
        let d_rope_sin_row = Arc::new(
            api::zeros::<f32>(&[rope_half])
                .sync_on(matmul.stream())
                .expect("d_rope_sin_row alloc failed"),
        );

        // Extract device + its primary context before moving `matmul` into
        // the struct (cuda-oxide v0.5.0: streams/events are created on the
        // Context, not the Device).
        let device = Arc::new(matmul.stream().context().device());
        let ctx = device
            .primary_context()
            .expect("CutileGpuModel: primary context failed");
        let stream_kv = ctx
            .new_stream()
            .expect("CutileGpuModel: stream_kv creation failed");
        let event_fork = ctx
            .new_event()
            .expect("CutileGpuModel: event_fork creation failed");
        let event_kv_done = ctx
            .new_event()
            .expect("CutileGpuModel: event_kv_done creation failed");

        // -- Batch decode graph pre-allocations --------------------------------
        // Check whether q, k, o, gate, up projections are Q4K in every layer.
        // v_proj and down_proj may be Q4K or Q6K (Q4_K_M uses Q6K for both);
        // they are handled via sequential per-seq Q6K GEMVs in the inner loop.
        let all_proj_q4k = (0..config.num_layers).all(|l| {
            let p = format!("model.layers.{l}");
            [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
            ]
            .iter()
            .all(|w| dw_q4k.contains_key(&format!("{p}.{w}.weight")))
        });
        eprintln!("[batch_graph] all_proj_q4k={all_proj_q4k}");

        // Dynamic max_batch: query free VRAM after weight upload.
        let max_batch_graph = compute_max_batch(config, h_pad, q_dim, kv_dim, inter);

        let (
            max_batch_graph,
            d_embed_batch,
            batch_hidden,
            batch_normed1,
            batch_normed2,
            batch_gemv_q,
            batch_gemv_k,
            batch_gemv_v,
            batch_gemv_gate,
            batch_gemv_up,
            batch_gemv_o,
            batch_gemv_down,
            batch_q_seqs,
            batch_k_seqs,
            batch_v_seqs,
            batch_k_rot,
            batch_q_rot,
            batch_attn_out,
            batch_oproj_in,
            batch_post_attn_add_scratch,
            batch_ffn_add_scratch,
            batch_silu_out_scratch,
            batch_down_compact,
            batch_pre_attn_norm_scratch,
            batch_post_attn_norm_scratch,
            batch_final_norm_scratch,
            batch_q8_qs_h,
            batch_q8_ds_h,
            batch_q8_qs_i,
            batch_q8_ds_i,
            batch_silu_row_bufs,
            batch_src_k_ptrs_dev,
            batch_src_v_ptrs_dev,
            batch_attn_kv_lens_dev,
            batch_attn_all_k_ptrs,
            batch_attn_all_v_ptrs,
        ) = Self::alloc_batch_fields(
            matmul.stream(),
            max_batch_graph,
            h_pad,
            q_pad,
            q_dim,
            kv_dim,
            inter,
            inter_pad,
        )?;

        // Gemma-4 state: rope/norm scratches per layer class + the
        // per-layer scales (the CPU path reads layer_output_scale from the
        // GGUF; on GPU the f32 scalars are captured at upload).
        let g4 = config.gemma4.as_ref().map(|g4x| {
            let layer_output_scales = (0..config.num_layers)
                .map(|l| {
                    qw.get_f32(&format!("model.layers.{l}.layer_output_scale.weight"))
                        .map(|s| s[0])
                })
                .collect();
            G4State {
                ple_dim: g4x.ple_dim,
                head_dim_swa: g4x.head_dim_swa,
                head_dim_full: g4x.head_dim_full,
                kv_dim_pool: n_kv_heads * g4x.head_dim_swa.max(g4x.head_dim_full),
                layer_output_scales,
                rope_q_swa: RefCell::new(
                    RopeScratch::new(matmul.stream(), n_heads, g4x.head_dim_swa)
                        .expect("g4 rope scratch"),
                ),
                rope_k_swa: RefCell::new(
                    RopeScratch::new(matmul.stream(), n_kv_heads, g4x.head_dim_swa)
                        .expect("g4 rope scratch"),
                ),
                rope_q_full: RefCell::new(
                    RopeScratch::new(matmul.stream(), n_heads, g4x.head_dim_full)
                        .expect("g4 rope scratch"),
                ),
                rope_k_full: RefCell::new(
                    RopeScratch::new(matmul.stream(), n_kv_heads, g4x.head_dim_full)
                        .expect("g4 rope scratch"),
                ),
                qnorm_swa: RefCell::new(
                    RmsnormScratch::new(matmul.stream(), n_heads, g4x.head_dim_swa)
                        .expect("g4 rmsnorm scratch"),
                ),
                qnorm_full: RefCell::new(
                    RmsnormScratch::new(matmul.stream(), n_heads, g4x.head_dim_full)
                        .expect("g4 rmsnorm scratch"),
                ),
                knorm_swa: RefCell::new(
                    RmsnormScratch::new(matmul.stream(), n_kv_heads, g4x.head_dim_swa)
                        .expect("g4 rmsnorm scratch"),
                ),
                knorm_full: RefCell::new(
                    RmsnormScratch::new(matmul.stream(), n_kv_heads, g4x.head_dim_full)
                        .expect("g4 rmsnorm scratch"),
                ),
                vnorm_swa: RefCell::new(
                    RmsnormScratch::new(matmul.stream(), n_kv_heads, g4x.head_dim_swa)
                        .expect("g4 rmsnorm scratch"),
                ),
                vnorm_full: RefCell::new(
                    RmsnormScratch::new(matmul.stream(), n_kv_heads, g4x.head_dim_full)
                        .expect("g4 rmsnorm scratch"),
                ),
                ple_norm: RefCell::new(
                    RmsnormScratch::new(matmul.stream(), config.num_layers, g4x.ple_dim.max(1))
                        .expect("g4 rmsnorm scratch"),
                ),
                ple_indevice: RefCell::new(None),
                q_pad_buf: RefCell::new(None),
                k_stage: RefCell::new(None),
                v_stage: RefCell::new(None),
                attn_gather_buf: RefCell::new(None),
                ple_slice_buf: RefCell::new(None),
                scale_buf: RefCell::new(None),
                gelu_bufs: RefCell::new(HashMap::new()),
                gemv_pad_bufs: RefCell::new(HashMap::new()),
                add_bufs: RefCell::new(HashMap::new()),
            }
        });

        // MLA state: rope scratches over the compact rope portion (64 on
        // V2-Lite), the latent norm scratch, and the staging buffers
        // (lazily sized by the forward).
        let mla = config.mla.as_ref().map(|mlax| {
            let kv_dim_pool = {
                let mut pool = 1usize;
                while pool < mlax.cache_dim() {
                    pool *= 2;
                }
                pool
            };
            MlaGpuState {
                kv_dim_pool,
                c_tile: 64,
                latent_norm: RefCell::new(
                    RmsnormScratch::new(matmul.stream(), 1, mlax.kv_lora_rank)
                        .expect("mla latent norm scratch"),
                ),
                qa_norm: RefCell::new(
                    RmsnormScratch::new(
                        matmul.stream(),
                        1,
                        mlax.q_lora_rank.max(mlax.kv_lora_rank),
                    )
                    .expect("mla qa norm scratch"),
                ),
                mla_out_bufs: RefCell::new(HashMap::new()),
                moe_expert_bufs: RefCell::new([None, None]),
                q_attn_buf: RefCell::new(None),
                k_pad_buf: RefCell::new(None),
                q_nope_buf: RefCell::new(None),
                q_abs_buf: RefCell::new(None),
                q_pe_buf: RefCell::new(None),
                lat_buf: RefCell::new(None),
                v_h_buf: RefCell::new(None),
                attn_out_buf: RefCell::new(None),
                gemv_pad_bufs: RefCell::new(HashMap::new()),
                add_bufs: RefCell::new(HashMap::new()),
                silu_bufs: RefCell::new(HashMap::new()),
                moe_x_buf: RefCell::new(None),
                moe_acc: RefCell::new([None, None]),
                moe_inv_buf: RefCell::new(None),
                moe_w_buf: RefCell::new(None),
                rope_cos: RefCell::new(None),
                rope_sin: RefCell::new(None),
                rope_pos_key: RefCell::new(Vec::new()),
                rope_z_k: RefCell::new(None),
                rope_z_q: RefCell::new(None),
                kb_blobs: RefCell::new(HashMap::new()),
                vb_blobs: RefCell::new(HashMap::new()),
                q_lat_buf: RefCell::new(None),
                fa_out_buf: RefCell::new(None),
                fa_m_parts: RefCell::new(None),
                fa_l_parts: RefCell::new(None),
                fa_acc_parts: RefCell::new(None),
                fa_splits: Cell::new(0),
                moe_x_qs: RefCell::new(HashMap::new()),
                moe_x_ds: RefCell::new(HashMap::new()),
                moe_g_out: RefCell::new(None),
                moe_down_x: RefCell::new(None),
                moe_sel_expert: RefCell::new(None),
                moe_sel_weight: RefCell::new(None),
                moe_route_bias: RefCell::new(HashMap::new()),
                moe_route_score: RefCell::new(None),
                moe_route_mask: RefCell::new(None),
                moe_u_out: RefCell::new(None),
                moe_slots: RefCell::new(None),
            }
        });

        // The batched absorb/v_b kernels' whole-blob f32 weights.
        if let Some(ms) = mla.as_ref() {
            for (kind, name, w) in mla_blobs {
                let tensor: Arc<Tensor<f32>> =
                    api::copy_host_vec_to_device(&Arc::new(w))
                        .sync_on(matmul.stream())
                        .map_err(|e| tempura_kernels::KernelError::InvalidConfig(
                            e.to_string(),
                        ))?
                        .into();
                let mut bufs = if kind == 0 {
                    ms.kb_blobs.borrow_mut()
                } else {
                    ms.vb_blobs.borrow_mut()
                };
                bufs.insert(name, tensor);
            }
        }

        let model = Self {
            config: config.clone(),
            g4,
            mla,
            slot_capacity: RefCell::new([0usize; NUM_SLOTS]),
            is_hybrid: config.layer_kinds.is_some(),
            layer_kinds: config.layer_kinds.clone(),
            hadamard: qw.hadamard.clone(),
            hd: RefCell::new(tempura_kernels::cutile_hadamard::CutileHadamard::new()),
            hd_signs: RefCell::new(HashMap::new()),
            dn_state: RefCell::new(if config.layer_kinds.is_some() {
                Some(crate::deltanet_state::DeltaNetState::new(config))
            } else {
                None
            }),
            gdn: RefCell::new(gdn_state),
            hybrid_attn: RefCell::new(hybrid_attn_state),
            gdn_pad_scratch: RefCell::new(HashMap::new()),
            hybrid_h_pad_scratch: RefCell::new(HashMap::new()),
            hybrid_resid_add_scratch: RefCell::new(None),
            h_pad,
            q_pad,
            inter_pad,
            device_weights: dw,
            device_weights_q4k: dw_q4k,
            device_weights_q2: dw_q2,
            device_weights_q6k: dw_q6k,
            device_weights_mxfp4: HashMap::new(),
            device_weights_mxfp4_tiled: dw_mxfp4_tiled,
            mxfp4_gemm,
            mxfp4_act_packed: mxfp4_batch_act_packed,
            mxfp4_act_scales: mxfp4_batch_act_scales,
            mxfp4_out_inter: None,
            mxfp4_out_h: None,
            norm_weights: nw,
            qkv_biases,
            matmul,
            q4k_gemv,
            q2_gemv,
            q6k_gemv,
            oxide_q2_gemv,
            oxide_decode_attn,
            attn_splitk_scratch,
            debug_nan_trace,
            oxide_q4k_gemv,
            oxide_q6k_gemv,
            flash_attn,
            cutile_rmsnorm,
            cutile_rope,
            cutile_elementwise,
            scratch: RefCell::new(std::array::from_fn(|_| None)),
            eagle: None,
            q_rope_scratch: RefCell::new(q_rope_scratch),
            k_rope_scratch: RefCell::new(k_rope_scratch),
            prefill_q_rope_scratch: RefCell::new(prefill_q_rope_scratch),
            prefill_k_rope_scratch: RefCell::new(prefill_k_rope_scratch),
            pre_attn_norm_scratch: RefCell::new(pre_attn_norm_scratch),
            attn_post_norm_scratch: RefCell::new(attn_post_norm_scratch),
            ffn_post_norm_scratch: RefCell::new(ffn_post_norm_scratch),
            prefill_attn_post_norm_scratch: RefCell::new(prefill_attn_post_norm_scratch),
            prefill_ffn_post_norm_scratch: RefCell::new(prefill_ffn_post_norm_scratch),
            post_attn_norm_scratch: RefCell::new(post_attn_norm_scratch),
            post_attn_add_scratch: RefCell::new(post_attn_add_scratch),
            ffn_add_scratch: RefCell::new(ffn_add_scratch),
            attn_out_scratch: RefCell::new(attn_out_scratch),
            attn_pad_scratch: RefCell::new(std::collections::HashMap::new()),
            mxfp4_compact_scratch: RefCell::new(std::collections::HashMap::new()),
            oproj_pad_scratch: RefCell::new(std::collections::HashMap::new()),
            down_pad_scratch: RefCell::new(std::collections::HashMap::new()),
            prefill_attn_scratch: RefCell::new(PrefillAttnScratch::default()),
            silu_out_scratch: RefCell::new(silu_out_scratch),
            prefill_pre_attn_norm_scratch: RefCell::new(prefill_pre_attn_norm_scratch),
            prefill_post_attn_norm_scratch: RefCell::new(prefill_post_attn_norm_scratch),
            prefill_post_attn_add_scratch: RefCell::new(None),
            prefill_ffn_add_scratch: RefCell::new(None),
            prefill_silu_scratch: RefCell::new(None),
            down_proj_pad_scratch: RefCell::new(down_proj_pad_scratch),
            prefill_scratch: RefCell::new(std::array::from_fn(|_| None)),
            prefill_mxfp4_packed: RefCell::new(None),
            prefill_mxfp4_scales: RefCell::new(None),
            d_embed,
            d_kv_len,
            kv_len_stage,
            nograph: RefCell::new(NoGraphBatchScratch::default()),
            ragged_batch_graphs: RefCell::new(std::collections::HashMap::new()),
            ragged_graph_state: RefCell::new(None),
            d_positions,
            d_kv_write_offset,
            d_rope_cos_row,
            d_rope_sin_row,
            kv_scatter_write,
            final_norm_scratch: RefCell::new(final_norm_scratch),
            cached_decode_graph: RefCell::new(None),
            pooled_decode_graphs: RefCell::new(HashMap::new()),
            cached_prefill_graph: RefCell::new(None),
            prefill_last_key: RefCell::new(None),
            prefill_last_row: RefCell::new(None),
            quant_share_active: Cell::new(false),
            quant_share_gen: Cell::new(0),
            quant_share_cache: RefCell::new(HashMap::new()),
            greedy_argmax,
            greedy_out,
            stream_kv,
            event_fork,
            event_kv_done,
            // Batch graph fields
            max_batch_graph,
            d_embed_batch,
            batch_hidden,
            batch_normed1,
            batch_normed2,
            batch_gemv_q,
            batch_gemv_k,
            batch_gemv_v,
            batch_gemv_gate,
            batch_gemv_up,
            batch_gemv_o,
            batch_gemv_down,
            batch_q_seqs,
            batch_k_seqs,
            batch_v_seqs,
            batch_k_rot,
            batch_q_rot,
            batch_attn_out,
            batch_oproj_in,
            batch_post_attn_add_scratch,
            batch_ffn_add_scratch,
            batch_silu_out_scratch,
            batch_down_compact,
            batch_pre_attn_norm_scratch,
            batch_post_attn_norm_scratch,
            batch_final_norm_scratch,
            batch_q8_qs_h,
            batch_q8_ds_h,
            batch_q8_qs_i,
            batch_q8_ds_i,
            batch_silu_row_bufs,
            batch_src_k_ptrs_dev,
            batch_src_v_ptrs_dev,
            batch_attn_kv_lens_dev,
            batch_attn_all_k_ptrs,
            batch_attn_all_v_ptrs,
            cached_batch_graph: RefCell::new(None),
            cached_mxfp4_batch_graph: RefCell::new(None),
            all_proj_q4k,
        };
        eprintln!("[cutile] warming up kernel specializations...");
        model.preallocate_scratch();
        model.warmup_gemms();
        eprintln!("[cutile] kernel warmup complete");
        Ok(model)
    }

    /// Upload all projection weights from `mw` (already f32) to the GPU.
    pub fn from_f32(
        mw: &crate::weights::ModelWeights,
        config: &ModelConfig,
    ) -> Result<Self, tempura_kernels::KernelError> {
        let matmul = CutileMatMul::new()?;
        let flash_attn = CutileFlashAttention::new()?;
        // Gemma-2 attention logit softcapping (every flash/decode launch
        // inherits it; the oxide PTX decode-attn cannot -- gated off below).
        // TEMPURA_NO_ATTN_SOFTCAP=1 bisects the GPU softcap off.
        let mut flash_attn = flash_attn;
        flash_attn.set_attn_softcap(
            config
                .attn_logit_softcapping
                .filter(|_| std::env::var("TEMPURA_NO_ATTN_SOFTCAP").is_err()),
        );
        let mut dw: HashMap<String, DeviceWeight> = HashMap::new();
        let mut nw: HashMap<String, Arc<Tensor<f32>>> = HashMap::new();
        let mut qkv_biases: HashMap<String, Arc<Tensor<f32>>> = HashMap::new();

        let h = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads;
        let head_dim = config.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = config.intermediate_size;
        let vocab = config.vocab_size;

        let h_pad = next_pow2(h.div_ceil(BK) * BK);
        let q_pad = next_pow2(q_dim.div_ceil(BK) * BK);
        let inter_pad = next_pow2(inter.div_ceil(BK) * BK);

        let mut try_upload = |name: &str, n: usize, k: usize| -> Result<(), _> {
            if let Some(data) = mw.get(name) {
                Self::upload(&matmul, &mut dw, name, data, n, k)?;
            }
            Ok(())
        };

        try_upload("lm_head.weight", vocab, h)?;
        for layer in 0..config.num_layers {
            let p = format!("model.layers.{layer}");
            try_upload(&format!("{p}.self_attn.q_proj.weight"), q_dim, h)?;
            try_upload(&format!("{p}.self_attn.k_proj.weight"), kv_dim, h)?;
            try_upload(&format!("{p}.self_attn.v_proj.weight"), kv_dim, h)?;
            try_upload(&format!("{p}.self_attn.o_proj.weight"), h, q_dim)?;
            try_upload(&format!("{p}.mlp.gate_proj.weight"), inter, h)?;
            try_upload(&format!("{p}.mlp.up_proj.weight"), inter, h)?;
            try_upload(&format!("{p}.mlp.down_proj.weight"), h, inter)?;

            if let Some(w) = mw.get(&format!("{p}.input_layernorm.weight")) {
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    &format!("{p}.input_layernorm.weight"),
                    w,
                    h,
                    h_pad,
                )?;
            }
            if let Some(w) = mw.get(&format!("{p}.post_attention_layernorm.weight")) {
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    &format!("{p}.post_attention_layernorm.weight"),
                    w,
                    h,
                    h_pad,
                )?;
            }
            // Gemma-2 output norms (attn / FFN outputs before the residual
            // adds; GGUF post_attention_norm / post_ffw_norm).
            if let Some(w) = mw.get(&format!("{p}.self_attn.post_attention_norm.weight")) {
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    &format!("{p}.self_attn.post_attention_norm.weight"),
                    w,
                    h,
                    h_pad,
                )?;
            }
            if let Some(w) = mw.get(&format!("{p}.mlp.post_ffw_norm.weight")) {
                Self::upload_norm_weight(
                    matmul.stream(),
                    &mut nw,
                    &format!("{p}.mlp.post_ffw_norm.weight"),
                    w,
                    h,
                    h_pad,
                )?;
            }
        }

        if let Some(w) = mw.get("model.norm.weight") {
            Self::upload_norm_weight(matmul.stream(), &mut nw, "model.norm.weight", w, h, h_pad)?;
        }

        let q4k_gemv = CutileQ4Gemv::from_stream(matmul.stream().clone());
        let q2_gemv = CutileQ2Gemv::from_stream(matmul.stream().clone());
        let q6k_gemv = CutileQ6kGemv::from_stream(matmul.stream().clone());
        let cutile_rmsnorm = CutileRmsNorm::new()?;
        let mut cutile_rope = CutileRoPE::new()?;
        let cutile_elementwise = CutileElementwise::new()?;

        // Attempt to load the oxide-compiled Q2_0, Q4_K, and Q6_K GEMV kernels.
        // NOTE on the oxide decode-attn + Gemma-2: the PTX kernel has no
        // attention-softcap support, but cutile_decode_attn (which does) is
        // BROKEN -- GPU decode corr 0.66 vs 0.9973 on the oxide kernel at
        // identical inputs (Gemma-2 3-token probe, 2026-11-10; every
        // previously validated model used the oxide kernel in the graph
        // path, so cutile_decode_attn was never exercised). The softcap is
        // inert at ppl context lengths (tempura CPU matched llama.cpp at
        // 1.0006x without it), so softcap models keep the oxide kernel.
        // Follow-ups: fix cutile_decode_attn; add softcap to the oxide PTX
        // for long contexts (scores exceed the 50 cap beyond ~4k ctx).
        let softcap_model = false;
        let oxide_q2_gemv = OxideQ2Gemv::try_load(matmul.stream().clone());
        let oxide_q4k_gemv = OxideQ4kGemv::try_load(matmul.stream().clone());
        let oxide_q6k_gemv = OxideQ6kGemv::try_load(matmul.stream().clone());
        let oxide_decode_attn = if softcap_model {
            eprintln!("[cutile] oxide decode-attn disabled (attention softcapping -- PTX kernel has no softcap support)");
            None
        } else {
            match OxideDecodeAttn::new(matmul.stream().clone()) {
            Ok(oda) => {
                eprintln!(
                    "[cutile] oxide decode-attn loaded (batch={}, splitk={})",
                    oda.has_batch(),
                    oda.has_splitk()
                );
                Some(oda)
            }
            Err(e) => {
                eprintln!("[cutile] oxide decode-attn unavailable: {e}");
                None
            }
        }
        };
        // Split-K decode attention scratch: one stable-address buffer for the
        // CUDA graph's lifetime (pointer baked in at capture, never reallocated).
        let attn_splitk_scratch = oxide_decode_attn
            .as_ref()
            .filter(|oda| oda.has_splitk())
            .map(|_| {
                Arc::new(
                    api::zeros::<f32>(&[OxideDecodeAttn::splitk_scratch_len(n_heads, head_dim)])
                        .sync_on(matmul.stream())
                        .expect("splitk attn scratch: device allocation failed"),
                )
            });
        // GPU greedy argmax (decode fast path) + its stable-address packed
        // output buffer (re-zeroed via cuMemsetD32Async before each launch).
        let (greedy_argmax, greedy_out) = {
            let ga =
                tempura_kernels::greedy_argmax::GreedyArgmax::try_load(matmul.stream().clone());
            let out = ga.as_ref().map(|_| {
                Arc::new(
                    api::zeros::<u32>(&[2])
                        .sync_on(matmul.stream())
                        .expect("greedy argmax out buffer alloc"),
                )
            });
            (ga, out)
        };
        let debug_nan_trace = std::env::var("TEMPURA_DEBUG_NAN").is_ok();
        let kv_scatter_write =
            KvScatterWrite::new().expect("KvScatterWrite: failed to load scatter-write PTX kernel");

        // Pre-compute the full RoPE frequency table on the GPU once.
        cutile_rope.set_mscale(config.rope_attn_factor);
        // Full-context table: the KV page pool (p20 4b-2) lifts the GPU
        // context cap past the old 4096 -- positions >= the table max
        // read past the cos/sin table and produce garbage rotations
        // (found 2026-11-13: ppl 2716 at ctx 8192; prefill-half ended
        // exactly at position 4095).  Worst case ~67MB VRAM at 131k ctx.
        cutile_rope.precompute_table(
            config.max_seq_len,
            head_dim,
            config.rope_theta,
            matmul.stream(),
        )?;

        // Scratch for exactly one decode step (seq_len=1). Prefill uses its own
        // scratch pair (prefill_q/k_rope_scratch) that grows to the chunk size
        // via ensure_capacity -- never shared with the graph-captured decode
        // path, whose pointer-baked buffers must not move.
        // Use the shared matmul stream so RoPE scratch buffers are on the same stream
        // as all other GPU operations -- eliminates cross-stream synchronization overhead.
        let rope_cap = 1usize;
        let q_rope_scratch = RopeScratch::new(matmul.stream(), rope_cap * n_heads, head_dim)?;
        let k_rope_scratch = RopeScratch::new(matmul.stream(), rope_cap * n_kv_heads, head_dim)?;
        let prefill_q_rope_scratch =
            RopeScratch::new(matmul.stream(), rope_cap * n_heads, head_dim)?;
        let prefill_k_rope_scratch =
            RopeScratch::new(matmul.stream(), rope_cap * n_kv_heads, head_dim)?;
        let pre_attn_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let attn_post_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let ffn_post_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let prefill_attn_post_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let prefill_ffn_post_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let post_attn_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let final_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let prefill_pre_attn_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let prefill_post_attn_norm_scratch = RmsnormScratch::new(matmul.stream(), 1, h_pad)?;
        let add_alloc = |n: usize| -> Option<Arc<Tensor<f32>>> {
            Some(Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(matmul.stream())
                    .expect("add_device scratch: device allocation failed"),
            ))
        };
        let post_attn_add_scratch = add_alloc(h_pad);
        let ffn_add_scratch = add_alloc(h_pad);
        let attn_out_scratch = add_alloc(q_dim);
        const SILU_B: usize = 32;
        let silu_out_scratch = add_alloc(inter.div_ceil(SILU_B) * SILU_B);

        let down_proj_pad_scratch = if inter_pad != inter {
            add_alloc(inter_pad)
        } else {
            None
        };

        // Pre-allocate the embedding input buffer for CUDA graph decode.
        let d_embed = Arc::new(
            api::zeros::<f32>(&[h_pad])
                .sync_on(matmul.stream())
                .expect("d_embed: device allocation failed"),
        );

        // Device-side decode scalars for single-capture CUDA graph (Opt 5).
        let d_kv_len = Arc::new(
            api::zeros::<f32>(&[1])
                .sync_on(matmul.stream())
                .expect("d_kv_len alloc failed"),
        );
        let kv_len_stage = std::cell::RefCell::new(vec![0.0f32]);
        let d_positions = Arc::new(
            api::zeros::<f32>(&[1])
                .sync_on(matmul.stream())
                .expect("d_positions alloc failed"),
        );
        let d_kv_write_offset = Arc::new(
            api::zeros::<i32>(&[1])
                .sync_on(matmul.stream())
                .expect("d_kv_write_offset alloc failed"),
        );
        // One-row cos/sin buffers for CUDA-graph-stable RoPE (gathered in-graph
        // by d2d_gather_row reading the position from d_positions).
        let rope_half = config.head_dim / 2;
        let d_rope_cos_row = Arc::new(
            api::zeros::<f32>(&[rope_half])
                .sync_on(matmul.stream())
                .expect("d_rope_cos_row alloc failed"),
        );
        let d_rope_sin_row = Arc::new(
            api::zeros::<f32>(&[rope_half])
                .sync_on(matmul.stream())
                .expect("d_rope_sin_row alloc failed"),
        );

        // Extract device + its primary context before moving `matmul` into
        // the struct (cuda-oxide v0.5.0: streams/events are created on the
        // Context, not the Device).
        let device = Arc::new(matmul.stream().context().device());
        let ctx = device
            .primary_context()
            .expect("CutileGpuModel: primary context failed");
        let stream_kv = ctx
            .new_stream()
            .expect("CutileGpuModel: stream_kv creation failed");
        let event_fork = ctx
            .new_event()
            .expect("CutileGpuModel: event_fork creation failed");
        let event_kv_done = ctx
            .new_event()
            .expect("CutileGpuModel: event_kv_done creation failed");

        // Dynamic max_batch: query free VRAM after weight upload.
        let max_batch_graph = compute_max_batch(config, h_pad, q_dim, kv_dim, inter);

        let (
            max_batch_graph,
            d_embed_batch,
            batch_hidden,
            batch_normed1,
            batch_normed2,
            batch_gemv_q,
            batch_gemv_k,
            batch_gemv_v,
            batch_gemv_gate,
            batch_gemv_up,
            batch_gemv_o,
            batch_gemv_down,
            batch_q_seqs,
            batch_k_seqs,
            batch_v_seqs,
            batch_k_rot,
            batch_q_rot,
            batch_attn_out,
            batch_oproj_in,
            batch_post_attn_add_scratch,
            batch_ffn_add_scratch,
            batch_silu_out_scratch,
            batch_down_compact,
            batch_pre_attn_norm_scratch,
            batch_post_attn_norm_scratch,
            batch_final_norm_scratch,
            batch_q8_qs_h,
            batch_q8_ds_h,
            batch_q8_qs_i,
            batch_q8_ds_i,
            batch_silu_row_bufs,
            batch_src_k_ptrs_dev,
            batch_src_v_ptrs_dev,
            batch_attn_kv_lens_dev,
            batch_attn_all_k_ptrs,
            batch_attn_all_v_ptrs,
        ) = Self::alloc_batch_fields(
            matmul.stream(),
            max_batch_graph,
            h_pad,
            q_pad,
            q_dim,
            kv_dim,
            inter,
            inter_pad,
        )?;

        let model = Self {
            config: config.clone(),
            h_pad,
            q_pad,
            inter_pad,
            g4: None,
            mla: None,
            slot_capacity: RefCell::new([0usize; NUM_SLOTS]),
            device_weights: dw,
            device_weights_q4k: HashMap::new(),
            device_weights_q2: HashMap::new(),
            device_weights_q6k: HashMap::new(),
            is_hybrid: false,
            layer_kinds: None,
            hadamard: None,
            hd: RefCell::new(tempura_kernels::cutile_hadamard::CutileHadamard::new()),
            hd_signs: RefCell::new(HashMap::new()),
            dn_state: RefCell::new(None),
            gdn: RefCell::new(None),
            hybrid_attn: RefCell::new(None),
            gdn_pad_scratch: RefCell::new(HashMap::new()),
            hybrid_h_pad_scratch: RefCell::new(HashMap::new()),
            hybrid_resid_add_scratch: RefCell::new(None),
            device_weights_mxfp4: HashMap::new(),
            device_weights_mxfp4_tiled: HashMap::new(),
            mxfp4_gemm: None,
            mxfp4_act_packed: None,
            mxfp4_act_scales: None,
            mxfp4_out_inter: None,
            mxfp4_out_h: None,
            norm_weights: nw,
            qkv_biases,
            matmul,
            q4k_gemv,
            q2_gemv,
            q6k_gemv,
            oxide_q2_gemv,
            oxide_decode_attn,
            attn_splitk_scratch,
            debug_nan_trace,
            oxide_q4k_gemv,
            oxide_q6k_gemv,
            flash_attn,
            cutile_rmsnorm,
            cutile_rope,
            cutile_elementwise,
            scratch: RefCell::new(std::array::from_fn(|_| None)),
            eagle: None,
            q_rope_scratch: RefCell::new(q_rope_scratch),
            k_rope_scratch: RefCell::new(k_rope_scratch),
            prefill_q_rope_scratch: RefCell::new(prefill_q_rope_scratch),
            prefill_k_rope_scratch: RefCell::new(prefill_k_rope_scratch),
            pre_attn_norm_scratch: RefCell::new(pre_attn_norm_scratch),
            attn_post_norm_scratch: RefCell::new(attn_post_norm_scratch),
            ffn_post_norm_scratch: RefCell::new(ffn_post_norm_scratch),
            prefill_attn_post_norm_scratch: RefCell::new(prefill_attn_post_norm_scratch),
            prefill_ffn_post_norm_scratch: RefCell::new(prefill_ffn_post_norm_scratch),
            post_attn_norm_scratch: RefCell::new(post_attn_norm_scratch),
            post_attn_add_scratch: RefCell::new(post_attn_add_scratch),
            ffn_add_scratch: RefCell::new(ffn_add_scratch),
            attn_out_scratch: RefCell::new(attn_out_scratch),
            attn_pad_scratch: RefCell::new(std::collections::HashMap::new()),
            mxfp4_compact_scratch: RefCell::new(std::collections::HashMap::new()),
            oproj_pad_scratch: RefCell::new(std::collections::HashMap::new()),
            down_pad_scratch: RefCell::new(std::collections::HashMap::new()),
            prefill_attn_scratch: RefCell::new(PrefillAttnScratch::default()),
            silu_out_scratch: RefCell::new(silu_out_scratch),
            prefill_pre_attn_norm_scratch: RefCell::new(prefill_pre_attn_norm_scratch),
            prefill_post_attn_norm_scratch: RefCell::new(prefill_post_attn_norm_scratch),
            prefill_post_attn_add_scratch: RefCell::new(None),
            prefill_ffn_add_scratch: RefCell::new(None),
            prefill_silu_scratch: RefCell::new(None),
            down_proj_pad_scratch: RefCell::new(down_proj_pad_scratch),
            prefill_scratch: RefCell::new(std::array::from_fn(|_| None)),
            prefill_mxfp4_packed: RefCell::new(None),
            prefill_mxfp4_scales: RefCell::new(None),
            d_embed,
            d_kv_len,
            kv_len_stage,
            nograph: RefCell::new(NoGraphBatchScratch::default()),
            ragged_batch_graphs: RefCell::new(std::collections::HashMap::new()),
            ragged_graph_state: RefCell::new(None),
            d_positions,
            d_kv_write_offset,
            d_rope_cos_row,
            d_rope_sin_row,
            kv_scatter_write,
            final_norm_scratch: RefCell::new(final_norm_scratch),
            cached_decode_graph: RefCell::new(None),
            pooled_decode_graphs: RefCell::new(HashMap::new()),
            cached_prefill_graph: RefCell::new(None),
            prefill_last_key: RefCell::new(None),
            prefill_last_row: RefCell::new(None),
            quant_share_active: Cell::new(false),
            quant_share_gen: Cell::new(0),
            quant_share_cache: RefCell::new(HashMap::new()),
            greedy_argmax,
            greedy_out,
            stream_kv,
            event_fork,
            event_kv_done,
            // Batch graph fields
            max_batch_graph,
            d_embed_batch,
            batch_hidden,
            batch_normed1,
            batch_normed2,
            batch_gemv_q,
            batch_gemv_k,
            batch_gemv_v,
            batch_gemv_gate,
            batch_gemv_up,
            batch_gemv_o,
            batch_gemv_down,
            batch_q_seqs,
            batch_k_seqs,
            batch_v_seqs,
            batch_k_rot,
            batch_q_rot,
            batch_attn_out,
            batch_oproj_in,
            batch_post_attn_add_scratch,
            batch_ffn_add_scratch,
            batch_silu_out_scratch,
            batch_down_compact,
            batch_pre_attn_norm_scratch,
            batch_post_attn_norm_scratch,
            batch_final_norm_scratch,
            batch_q8_qs_h,
            batch_q8_ds_h,
            batch_q8_qs_i,
            batch_q8_ds_i,
            batch_silu_row_bufs,
            batch_src_k_ptrs_dev,
            batch_src_v_ptrs_dev,
            batch_attn_kv_lens_dev,
            batch_attn_all_k_ptrs,
            batch_attn_all_v_ptrs,
            cached_batch_graph: RefCell::new(None),
            cached_mxfp4_batch_graph: RefCell::new(None),
            all_proj_q4k: false, // from_f32 uses f32 weights, not Q4K
        };
        eprintln!("[cutile] warming up kernel specializations...");
        model.preallocate_scratch();
        model.warmup_gemms();
        eprintln!("[cutile] kernel warmup complete");
        Ok(model)
    }

    /// Return the CUDA stream used by the GPU model.
    ///
    /// Share this with `CutileKvCache::new` so that KV-cache uploads are
    /// sequenced on the same stream as the GEMM kernels.
    pub fn stream(&self) -> Arc<cuda_core::Stream> {
        self.matmul.stream().clone()
    }

    /// Free VRAM in bytes, binding the model's primary context to the
    /// calling thread first.  The driver API needs a CURRENT context per
    /// thread; cuda-oxide ops bind internally, but a bare cuMemGetInfo_v2
    /// from a thread that never built the context (the engine thread)
    /// fails with rc=201 (INVALID_CONTEXT) and pool sizing sees 0 free.
    /// Whether this model is a hybrid (attention + DeltaNet) build routed
    /// through [`Self::forward_hybrid`] (v1: host-bridged attention/GDN).
    pub fn is_hybrid(&self) -> bool {
        self.is_hybrid
    }

    /// Whether the hybrid ATTENTION sublayers run on GPU (the weight set
    /// uploaded; TEMPURA_NO_ATTN_GPU=1 declines).
    pub fn hybrid_attn_enabled(&self) -> bool {
        self.hybrid_attn.borrow().is_some()
    }

    /// Whether the GPU GDN path is active (weight set uploaded,
    /// TEMPURA_NO_GDN_GPU unset -- the host bridge covers otherwise).
    pub fn gdn_enabled(&self) -> bool {
        self.gdn.borrow().is_some()
    }

    pub fn free_vram_bytes(&self) -> usize {        let device = self.matmul.stream().context().device();
        let _ = device.primary_context().and_then(|c| c.bind_to_thread());
        let mut free: usize = 0;
        let mut total: usize = 0;
        let rc = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free as *mut _, &mut total as *mut _) };
        if rc != 0 {
            eprintln!("[cutile] cuMemGetInfo_v2 failed (rc={rc}); assuming 0 free VRAM");
            return 0;
        }
        free
    }

    /// Returns true if MXFP4 tiled batch GEMM is available (sm_120a hardware + weights loaded).
    pub fn has_mxfp4(&self) -> bool {
        self.mxfp4_gemm.is_some() && !self.device_weights_mxfp4_tiled.is_empty()
    }

    /// Number of MXFP4 tiled weight tensors currently loaded.
    pub fn mxfp4_weight_count(&self) -> usize {
        self.device_weights_mxfp4_tiled.len()
    }

    /// Number of MXFP4 tiled weight tensors (alias for bench reporting).
    pub fn mxfp4_tiled_count(&self) -> usize {
        self.device_weights_mxfp4_tiled.len()
    }

    /// True if the batch decode CUDA graph will use MXFP4 tensor-core dispatch.
    pub fn mxfp4_active(&self) -> bool {
        self.mxfp4_gemm.is_some()
            && self.mxfp4_act_packed.is_some()
            && !self.device_weights_mxfp4_tiled.is_empty()
    }

    /// Returns true if ALL Q4K projection layers have MXFP4 tiled weights loaded,
    /// making the MXFP4 batch graph eligible. This check is stable across all replays:
    /// device_weights_mxfp4_tiled is write-once at model load and never mutated during
    /// forward passes (proven by Kani: mxfp4_graph_eligibility_is_deterministic).
    fn mxfp4_eligible_for_batch_graph(&self) -> bool {
        if !self.mxfp4_active() {
            return false;
        }
        let cfg = &self.config;
        (0..cfg.num_layers).all(|l| {
            let p = format!("model.layers.{l}");
            let qw = format!("{p}.self_attn.q_proj.weight");
            let kw = format!("{p}.self_attn.k_proj.weight");
            let ow = format!("{p}.self_attn.o_proj.weight");
            let gatew = format!("{p}.mlp.gate_proj.weight");
            let upw = format!("{p}.mlp.up_proj.weight");
            // V and down projections stay as Q4K/Q6K (Q4_K_M format).
            [
                qw.as_str(),
                kw.as_str(),
                ow.as_str(),
                gatew.as_str(),
                upw.as_str(),
            ]
            .iter()
            .all(|n| self.device_weights_mxfp4_tiled.contains_key(*n))
        })
    }

    /// Maximum batch size supported by the CUDA graph decode path.
    pub fn max_batch_graph(&self) -> usize {
        self.max_batch_graph
    }

    /// Run all 7 MXFP4 GEMMs for one transformer layer and return elapsed seconds.
    ///
    /// Uses a pre-quantized random MXFP4 activation [m, h] as input.
    /// The output is discarded. Useful for benchmarking raw MXFP4 GEMM throughput
    /// without the overhead of activation quantization.
    ///
    /// Returns `None` when MXFP4 is not available or the model is not Q4K.
    pub fn bench_mxfp4_one_layer(&self, layer: usize, m: usize) -> Option<std::time::Duration> {
        use tempura_kernels::mxfp4::quantize_activation_to_mxfp4_tiled;

        let mxfp4 = self.mxfp4_gemm.as_ref()?;
        if self.device_weights_mxfp4_tiled.is_empty() {
            return None;
        }

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let p = format!("model.layers.{layer}");
        let stream = self.matmul.stream();

        // Pad m to nearest multiple of 16 (m16-tiles requirement).
        let m_pad = (m + 15) & !15;
        // Pad k to nearest multiple of 64 (k64-tiles requirement).
        let h_pad64 = (h + 63) & !63;
        let inter_pad64 = (inter + 63) & !63;

        // Build a random f32 activation [m_pad, h_pad64] and quantize to MXFP4.
        // All m_pad rows carry live data here (bench input), so m_valid = m_pad.
        let act_h_f32: Vec<f32> = (0..m_pad * h_pad64).map(|i| (i as f32) * 0.001).collect();
        let (act_h_packed, act_h_scales) =
            quantize_activation_to_mxfp4_tiled(&act_h_f32, m_pad, h_pad64, m_pad);

        let act_i_f32: Vec<f32> = (0..m_pad * inter_pad64)
            .map(|i| (i as f32) * 0.001)
            .collect();
        let (act_i_packed, act_i_scales) =
            quantize_activation_to_mxfp4_tiled(&act_i_f32, m_pad, inter_pad64, m_pad);

        // Upload activation MXFP4 tensors to GPU.
        let a_h_packed: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(act_h_packed))
            .sync_on(stream)
            .ok()?
            .into();
        let a_h_scales: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(act_h_scales))
            .sync_on(stream)
            .ok()?
            .into();
        let a_i_packed: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(act_i_packed))
            .sync_on(stream)
            .ok()?
            .into();
        let a_i_scales: Arc<Tensor<u8>> = api::copy_host_vec_to_device(&Arc::new(act_i_scales))
            .sync_on(stream)
            .ok()?
            .into();

        let mk_out_f32 = |rows: usize, cols: usize| -> Arc<Tensor<f32>> {
            Arc::new(
                api::zeros::<f32>(&[rows * cols])
                    .sync_on(stream)
                    .expect("bench_mxfp4_one_layer: output alloc"),
            )
        };

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        // Pre-allocate output tensors.
        let out_q = mk_out_f32(m_pad, q_dim);
        let out_k = mk_out_f32(m_pad, kv_dim);
        let out_v = mk_out_f32(m_pad, kv_dim);
        let out_o = mk_out_f32(m_pad, h);
        let out_gate = mk_out_f32(m_pad, inter);
        let out_up = mk_out_f32(m_pad, inter);
        let out_down = mk_out_f32(m_pad, h);

        let run_gemm = |a_packed: &Arc<Tensor<u8>>,
                        a_scales: &Arc<Tensor<u8>>,
                        wname: &str,
                        out: &Arc<Tensor<f32>>| {
            let dw = self.device_weights_mxfp4_tiled.get(wname)?;
            let k64_tiles = (dw.k / 64) as u32;
            mxfp4
                .forward(
                    a_packed,
                    a_scales,
                    &dw.packed,
                    &dw.tiled_scales,
                    out,
                    m_pad as u32,
                    dw.n as u32,
                    k64_tiles,
                )
                .ok()?;
            Some(())
        };

        // Warmup pass (one layer).
        run_gemm(
            &a_h_packed,
            &a_h_scales,
            &format!("{p}.self_attn.q_proj.weight"),
            &out_q,
        );
        run_gemm(
            &a_h_packed,
            &a_h_scales,
            &format!("{p}.self_attn.k_proj.weight"),
            &out_k,
        );
        run_gemm(
            &a_h_packed,
            &a_h_scales,
            &format!("{p}.self_attn.v_proj.weight"),
            &out_v,
        );
        run_gemm(
            &a_h_packed,
            &a_h_scales,
            &format!("{p}.self_attn.o_proj.weight"),
            &out_o,
        );
        run_gemm(
            &a_h_packed,
            &a_h_scales,
            &format!("{p}.mlp.gate_proj.weight"),
            &out_gate,
        );
        run_gemm(
            &a_h_packed,
            &a_h_scales,
            &format!("{p}.mlp.up_proj.weight"),
            &out_up,
        );
        run_gemm(
            &a_i_packed,
            &a_i_scales,
            &format!("{p}.mlp.down_proj.weight"),
            &out_down,
        );
        unsafe { stream.synchronize().ok()? };

        // Timed pass.
        let t0 = std::time::Instant::now();
        const ITERS: usize = 50;
        for _ in 0..ITERS {
            run_gemm(
                &a_h_packed,
                &a_h_scales,
                &format!("{p}.self_attn.q_proj.weight"),
                &out_q,
            );
            run_gemm(
                &a_h_packed,
                &a_h_scales,
                &format!("{p}.self_attn.k_proj.weight"),
                &out_k,
            );
            run_gemm(
                &a_h_packed,
                &a_h_scales,
                &format!("{p}.self_attn.v_proj.weight"),
                &out_v,
            );
            run_gemm(
                &a_h_packed,
                &a_h_scales,
                &format!("{p}.self_attn.o_proj.weight"),
                &out_o,
            );
            run_gemm(
                &a_h_packed,
                &a_h_scales,
                &format!("{p}.mlp.gate_proj.weight"),
                &out_gate,
            );
            run_gemm(
                &a_h_packed,
                &a_h_scales,
                &format!("{p}.mlp.up_proj.weight"),
                &out_up,
            );
            run_gemm(
                &a_i_packed,
                &a_i_scales,
                &format!("{p}.mlp.down_proj.weight"),
                &out_down,
            );
        }
        unsafe { stream.synchronize().ok()? };
        Some(t0.elapsed() / ITERS as u32)
    }

    // -- device tensor helpers -------------------------------------------------

    /// Upload a host slice as a device tensor shaped `[rows, cols]`.
    fn to_device(&self, data: &[f32], rows: usize, cols: usize) -> Arc<Tensor<f32>> {
        let stream = self.matmul.stream();
        api::copy_host_vec_to_device(&Arc::new(data.to_vec()))
            .sync_on(stream)
            .expect("CutileGpuModel: host->device upload failed")
            .reshape(&[rows, cols])
            .expect("CutileGpuModel: reshape failed")
            .into()
    }

    /// Upload a host slice to a device tensor shaped `[rows, padded_cols]`, zero-padding
    /// each row from `real_cols` to `padded_cols` on the CPU before the transfer.
    ///
    /// When `padded_cols == real_cols` no temporary allocation is made.
    fn to_device_padded(
        &self,
        data: &[f32],
        rows: usize,
        real_cols: usize,
        padded_cols: usize,
    ) -> Arc<Tensor<f32>> {
        if padded_cols == real_cols {
            return self.to_device(data, rows, padded_cols);
        }
        let mut padded = vec![0.0f32; rows * padded_cols];
        for row in 0..rows {
            padded[row * padded_cols..row * padded_cols + real_cols]
                .copy_from_slice(&data[row * real_cols..(row + 1) * real_cols]);
        }
        self.to_device(&padded, rows, padded_cols)
    }

    fn download_device_tensor(&self, t: &Arc<Tensor<f32>>) -> Vec<f32> {
        t.to_host_vec()
            .sync_on(self.matmul.stream())
            .expect("CutileGpuModel: device->host download failed")
    }

    /// Download `[m, pad]` device rows as compact `[m, valid]` host rows
    /// (strips the zero pad tail).  Zero-copy full download when unpadded.
    fn download_rows_compact(&self, t: &Arc<Tensor<f32>>, m: usize, valid: usize) -> Vec<f32> {
        if t.size() == m * valid {
            return self.download_device_tensor(t);
        }
        assert_eq!(t.size() % m, 0, "download_rows_compact: rows don't divide");
        let pad = t.size() / m;
        let host = self.download_device_tensor(t);
        let mut out = Vec::with_capacity(m * valid);
        for r in 0..m {
            out.extend_from_slice(&host[r * pad..r * pad + valid]);
        }
        out
    }

    /// Download ONLY the last row of a `[m, pad]` device tensor, compacted
    /// to `valid` elements (the final-norm input of the hybrid forward: one
    /// row per forward, no full-tensor D2H).
    fn download_last_row_compact(&self, t: &Arc<Tensor<f32>>, m: usize, valid: usize) -> Vec<f32> {
        let pad = t.size() / m;
        if t.size() == m * valid {
            let host = self.download_device_tensor(t);
            return host[(m - 1) * valid..].to_vec();
        }
        let mut out = vec![0.0f32; valid];
        let src = t.device_pointer().cu_deviceptr() + (((m - 1) * pad) * std::mem::size_of::<f32>()) as u64;
        unsafe {
            cuda_core::memcpy_dtoh_async::<f32>(
                out.as_mut_ptr(),
                src,
                valid,
                self.matmul.stream(),
            )
        }
        .expect("download_last_row_compact: D->H copy failed");
        self.matmul
            .stream()
            .synchronize()
            .expect("download_last_row_compact: sync failed");
        out
    }

    /// Download logits and apply Gemma-2 final logit softcapping
    /// (tanh(x/cap)*cap) on the host. Greedy argmax is invariant under the
    /// monotonic map, so forward_greedy's GPU-side argmax needs no change.
    fn download_logits(&self, t: &Arc<Tensor<f32>>) -> Vec<f32> {
        let mut logits = self.download_device_tensor(t);
        crate::model::apply_final_logit_softcap(
            &mut logits,
            self.config.final_logit_softcapping,
        );
        logits
    }

    /// Residual add reusing a pre-allocated output buffer.
    ///
    /// For decode (n = h_pad, a power-of-2 value) the scratch buffer holds the
    /// previous call's result.  `Arc::try_unwrap` reclaims it once the caller's
    /// `hidden_dev` local is reassigned, eliminating the `api::zeros.sync_on`
    /// allocation overhead.  Pool miss falls back to a fresh allocation.
    fn add_device_scratch(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        n: usize,
        scratch: &mut Option<Arc<Tensor<f32>>>,
    ) -> Arc<Tensor<f32>> {
        // 256 f32 (1KB) per program: the original 32-element tiles moved only
        // 384B per block (2x128B reads + 128B store) and ran the [128,4096]
        // residual adds at ~690 GB/s -- half of DRAM peak (nsys 2026-10-29).
        // Elementwise add is bitwise-identical for any block size.
        const BLOCK: usize = 256;
        let stream = self.matmul.stream();
        let n_pad = n.div_ceil(BLOCK) * BLOCK;
        // Size check: a pooled buffer sized for a different n would partition
        // to more blocks than the inputs hold (OOB reads) or fewer (truncated
        // add) -- realloc on mismatch.
        let out_tensor = match scratch.take() {
            Some(arc) => match Arc::try_unwrap(arc) {
                Ok(tensor) => {
                    if tensor.size() == n_pad {
                        tensor
                            .reshape(&[n_pad])
                            .expect("add_device_scratch: reshape failed")
                    } else {
                        api::zeros::<f32>(&[n_pad])
                            .sync_on(stream)
                            .expect("add_device_scratch: alloc failed")
                    }
                }
                Err(arc_back) => {
                    *scratch = Some(arc_back);
                    api::zeros::<f32>(&[n_pad])
                        .sync_on(stream)
                        .expect("add_device_scratch: alloc failed")
                }
            },
            None => api::zeros::<f32>(&[n_pad])
                .sync_on(stream)
                .expect("add_device_scratch: alloc failed"),
        };
        let out_part = out_tensor.partition([BLOCK]);
        // SAFETY: kernel queued async; GPU stream ordering ensures a+b is visible
        // to subsequent kernels.  Caller (or downstream D->H) syncs before CPU read.
        let (out_part, _, _) = unsafe {
            tempura_kernels::cutile_elementwise::kernels::cutile_vector_add(
                out_part,
                a.clone(),
                b.clone(),
            )
            .generics(vec![BLOCK.to_string()])
            .async_on(stream)
            .expect("add_device_scratch: kernel failed")
        };
        let result = Arc::new(out_part.unpartition());
        *scratch = Some(result.clone());
        result
    }

    /// Allocate all pre-allocated device tensors required by the batch decode CUDA graph.
    ///
    /// Called once during model construction; the returned values are stored as struct fields.
    /// `mb` is the dynamic max-batch size computed from available GPU VRAM.
    #[allow(clippy::type_complexity)]
    fn alloc_batch_fields(
        stream: &Arc<cuda_core::Stream>,
        mb: usize,
        h_pad: usize,
        q_pad: usize,
        q_dim: usize,
        kv_dim: usize,
        inter: usize,
        inter_pad: usize,
    ) -> Result<
        (
            usize,                             // max_batch_graph
            Vec<Arc<Tensor<f32>>>,             // d_embed_batch
            Arc<Tensor<f32>>,                  // batch_hidden
            Arc<Tensor<f32>>,                  // batch_normed1
            Arc<Tensor<f32>>,                  // batch_normed2
            Arc<Tensor<f32>>,                  // batch_gemv_q
            Arc<Tensor<f32>>,                  // batch_gemv_k
            Arc<Tensor<f32>>,                  // batch_gemv_v
            Arc<Tensor<f32>>,                  // batch_gemv_gate
            Arc<Tensor<f32>>,                  // batch_gemv_up
            Arc<Tensor<f32>>,                  // batch_gemv_o
            Arc<Tensor<f32>>,                  // batch_gemv_down
            Vec<Arc<Tensor<f32>>>,             // batch_q_seqs
            Vec<Arc<Tensor<f32>>>,             // batch_k_seqs
            Vec<Arc<Tensor<f32>>>,             // batch_v_seqs
            Vec<Arc<Tensor<f32>>>,             // batch_k_rot
            Vec<Arc<Tensor<f32>>>,             // batch_q_rot
            Vec<Arc<Tensor<f32>>>,             // batch_attn_out
            Arc<Tensor<f32>>,                  // batch_oproj_in
            RefCell<Option<Arc<Tensor<f32>>>>, // batch_post_attn_add_scratch
            RefCell<Option<Arc<Tensor<f32>>>>, // batch_ffn_add_scratch
            RefCell<Option<Arc<Tensor<f32>>>>, // batch_silu_out_scratch
            Option<Arc<Tensor<f32>>>,          // batch_down_compact
            RefCell<RmsnormScratch>,           // batch_pre_attn_norm_scratch
            RefCell<RmsnormScratch>,           // batch_post_attn_norm_scratch
            RefCell<RmsnormScratch>,           // batch_final_norm_scratch
            Arc<Tensor<u32>>,                  // batch_q8_qs_h
            Arc<Tensor<u32>>,                  // batch_q8_ds_h
            Arc<Tensor<u32>>,                  // batch_q8_qs_i
            Arc<Tensor<u32>>,                  // batch_q8_ds_i
            Vec<Arc<Tensor<f32>>>,             // batch_silu_row_bufs
            cuda_core::sys::CUdeviceptr,       // batch_src_k_ptrs_dev
            cuda_core::sys::CUdeviceptr,       // batch_src_v_ptrs_dev
            cuda_core::sys::CUdeviceptr,       // batch_attn_kv_lens_dev
            cuda_core::sys::CUdeviceptr,       // batch_attn_all_k_ptrs
            cuda_core::sys::CUdeviceptr,       // batch_attn_all_v_ptrs
        ),
        tempura_kernels::KernelError,
    > {
        // mb is passed in from compute_max_batch (dynamic VRAM-based sizing).
        let af32 = |n: usize| -> Result<Arc<Tensor<f32>>, tempura_kernels::KernelError> {
            Ok(Arc::new(api::zeros::<f32>(&[n]).sync_on(stream).map_err(
                |e| tempura_kernels::KernelError::InvalidConfig(e.to_string()),
            )?))
        };
        let au32 = |n: usize| -> Result<Arc<Tensor<u32>>, tempura_kernels::KernelError> {
            Ok(Arc::new(api::zeros::<u32>(&[n]).sync_on(stream).map_err(
                |e| tempura_kernels::KernelError::InvalidConfig(e.to_string()),
            )?))
        };
        let vec_af32 = |n: usize| -> Result<Vec<Arc<Tensor<f32>>>, tempura_kernels::KernelError> {
            (0..mb).map(|_| af32(n)).collect()
        };

        let d_embed_batch = vec_af32(h_pad)?;
        let batch_hidden = af32(mb * h_pad)?;
        let batch_normed1 = af32(mb * h_pad)?;
        let batch_normed2 = af32(mb * h_pad)?;
        let batch_gemv_q = af32(mb * q_dim)?;
        let batch_gemv_k = af32(mb * kv_dim)?;
        let batch_gemv_v = af32(mb * kv_dim)?;
        let batch_gemv_gate = af32(mb * inter)?;
        let batch_gemv_up = af32(mb * inter)?;
        let batch_gemv_o = af32(mb * h_pad)?;
        let batch_gemv_down = af32(mb * h_pad)?;
        let batch_q_seqs = vec_af32(q_dim)?;
        let batch_k_seqs = vec_af32(kv_dim)?;
        let batch_v_seqs = vec_af32(kv_dim)?;
        let batch_k_rot = vec_af32(kv_dim)?;
        let batch_q_rot = vec_af32(q_pad)?;
        let batch_attn_out = vec_af32(q_dim)?;
        let batch_oproj_in = af32(mb * q_pad)?;

        const SILU_B: usize = 32;
        let batch_post_attn_add_scratch = RefCell::new(Some(af32(mb * h_pad)?));
        let batch_ffn_add_scratch = RefCell::new(Some(af32(mb * h_pad)?));
        let batch_silu_out_scratch =
            RefCell::new(Some(af32(mb * inter.div_ceil(SILU_B) * SILU_B)?));
        let batch_down_compact = if inter_pad != inter {
            Some(af32(mb * inter)?)
        } else {
            None
        };

        let batch_pre_attn_norm_scratch = RefCell::new(RmsnormScratch::new(stream, mb, h_pad)?);
        let batch_post_attn_norm_scratch = RefCell::new(RmsnormScratch::new(stream, mb, h_pad)?);
        let batch_final_norm_scratch = RefCell::new(RmsnormScratch::new(stream, mb, h_pad)?);

        // Q8_1 scratch for h-width projections (Q, K, V, O, gate, up).
        // k = h_pad (rounded up to h_pad which is a power of 2, divisible by 256).
        let h_k_total = mb * h_pad;
        let h_q8_blocks = h_k_total.div_ceil(32);
        let batch_q8_qs_h = au32(h_k_total / 4)?;
        let batch_q8_ds_h = au32(h_q8_blocks)?;

        // Q8_1 scratch for inter-width down projection.
        // k = inter (actual K, not padded; Q8_1 quantise sees k_total = mb * inter).
        let i_k_total = mb * inter;
        let i_q8_blocks = i_k_total.div_ceil(32);
        let batch_q8_qs_i = au32(i_k_total / 4)?;
        let batch_q8_ds_i = au32(i_q8_blocks)?;

        // Raw device pointer arrays [mb x u64] for batch KV scatter-write.
        // Allocated as raw cuMemAlloc'd memory (not a cuTile Tensor since u64 is unsupported).
        let ptr_bytes = (mb * std::mem::size_of::<u64>()) as usize;
        let mut batch_src_k_ptrs_dev: cuda_core::sys::CUdeviceptr = 0;
        let mut batch_src_v_ptrs_dev: cuda_core::sys::CUdeviceptr = 0;
        let rc = unsafe { cuda_core::sys::cuMemAlloc_v2(&mut batch_src_k_ptrs_dev, ptr_bytes) };
        if rc != 0 {
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "alloc_batch_fields: cuMemAlloc batch_src_k_ptrs failed: {rc}"
            )));
        }
        let rc = unsafe { cuda_core::sys::cuMemAlloc_v2(&mut batch_src_v_ptrs_dev, ptr_bytes) };
        if rc != 0 {
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_src_k_ptrs_dev) };
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "alloc_batch_fields: cuMemAlloc batch_src_v_ptrs failed: {rc}"
            )));
        }

        // Per-sequence kv_len array [mb x i32] for oxide_decode_attn_batch kernel.
        let kv_len_bytes = mb * std::mem::size_of::<i32>();
        let mut batch_attn_kv_lens_dev: cuda_core::sys::CUdeviceptr = 0;
        let rc =
            unsafe { cuda_core::sys::cuMemAlloc_v2(&mut batch_attn_kv_lens_dev, kv_len_bytes) };
        if rc != 0 {
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_src_k_ptrs_dev) };
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_src_v_ptrs_dev) };
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "alloc_batch_fields: cuMemAlloc batch_attn_kv_lens failed: {rc}"
            )));
        }

        // Per-layer K/V cache pointer arrays for oxide_decode_attn_batch.
        // MAX_ATTN_LAYERS=64 covers any realistic model; actual layers checked at runtime.
        const MAX_ATTN_LAYERS: usize = 64;
        let all_ptrs_bytes = MAX_ATTN_LAYERS * mb * std::mem::size_of::<u64>();
        let mut batch_attn_all_k_ptrs: cuda_core::sys::CUdeviceptr = 0;
        let mut batch_attn_all_v_ptrs: cuda_core::sys::CUdeviceptr = 0;
        let rc =
            unsafe { cuda_core::sys::cuMemAlloc_v2(&mut batch_attn_all_k_ptrs, all_ptrs_bytes) };
        if rc != 0 {
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_src_k_ptrs_dev) };
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_src_v_ptrs_dev) };
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_attn_kv_lens_dev) };
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "alloc_batch_fields: cuMemAlloc batch_attn_all_k_ptrs failed: {rc}"
            )));
        }
        let rc =
            unsafe { cuda_core::sys::cuMemAlloc_v2(&mut batch_attn_all_v_ptrs, all_ptrs_bytes) };
        if rc != 0 {
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_src_k_ptrs_dev) };
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_src_v_ptrs_dev) };
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_attn_kv_lens_dev) };
            let _ = unsafe { cuda_core::sys::cuMemFree_v2(batch_attn_all_k_ptrs) };
            return Err(tempura_kernels::KernelError::InvalidConfig(format!(
                "alloc_batch_fields: cuMemAlloc batch_attn_all_v_ptrs failed: {rc}"
            )));
        }

        // Sized inter_pad (not inter) because gemm_q6k_d2d_slot reshapes input to
        // next_pow2(k_blocks * Q6K_QK) = next_pow2(inter), which equals inter_pad.
        let batch_silu_row_bufs: Vec<Arc<Tensor<f32>>> =
            (0..mb).map(|_| af32(inter_pad)).collect::<Result<_, _>>()?;

        Ok((
            mb,
            d_embed_batch,
            batch_hidden,
            batch_normed1,
            batch_normed2,
            batch_gemv_q,
            batch_gemv_k,
            batch_gemv_v,
            batch_gemv_gate,
            batch_gemv_up,
            batch_gemv_o,
            batch_gemv_down,
            batch_q_seqs,
            batch_k_seqs,
            batch_v_seqs,
            batch_k_rot,
            batch_q_rot,
            batch_attn_out,
            batch_oproj_in,
            batch_post_attn_add_scratch,
            batch_ffn_add_scratch,
            batch_silu_out_scratch,
            batch_down_compact,
            batch_pre_attn_norm_scratch,
            batch_post_attn_norm_scratch,
            batch_final_norm_scratch,
            batch_q8_qs_h,
            batch_q8_ds_h,
            batch_q8_qs_i,
            batch_q8_ds_i,
            batch_silu_row_bufs,
            batch_src_k_ptrs_dev,
            batch_src_v_ptrs_dev,
            batch_attn_kv_lens_dev,
            batch_attn_all_k_ptrs,
            batch_attn_all_v_ptrs,
        ))
    }

    /// Upload a host slice to a **flat 1-D** device tensor of `rows * padded_cols`
    /// elements, zero-padding each row from `real_cols` to `padded_cols` on the CPU.
    ///
    /// Unlike `to_device_padded` this returns a 1-D tensor rather than `[rows, cols]`,
    /// which is the shape expected by the cuTile RMSNorm kernel partitioning.
    fn to_device_flat_padded(
        &self,
        data: &[f32],
        rows: usize,
        real_cols: usize,
        padded_cols: usize,
    ) -> Arc<Tensor<f32>> {
        let stream = self.matmul.stream();
        let v: Arc<Vec<f32>> = if padded_cols == real_cols {
            Arc::new(data.to_vec())
        } else {
            let mut v = vec![0.0f32; rows * padded_cols];
            for row in 0..rows {
                v[row * padded_cols..row * padded_cols + real_cols]
                    .copy_from_slice(&data[row * real_cols..(row + 1) * real_cols]);
            }
            Arc::new(v)
        };
        Arc::new(
            api::copy_host_vec_to_device(&v)
                .sync_on(stream)
                .expect("CutileGpuModel: host->device upload (flat) failed"),
        )
    }

    /// Prepare the attention output on device for the O-projection GEMM.
    ///
    /// The decode attention kernel returns a flat `[q_dim]` tensor.  The O-proj
    /// GEMM expects `[1, q_pad]`.  When `q_pad == q_dim` a zero-copy reshape is
    /// done.  Otherwise a zero-padded `[1, q_pad]` buffer is allocated on the
    /// GPU and the attention output is written into it via D->D copy -- no PCIe.
    fn attn_out_to_oproj_device(
        &self,
        attn_out: &Arc<Tensor<f32>>,
        q_dim: usize,
        q_pad: usize,
    ) -> Arc<Tensor<f32>> {
        self.attn_out_to_oproj_device_m(attn_out, q_dim, q_pad, 1)
    }

    /// Pre-allocate the [m, q_pad] attn-out pad buffer. MUST be called
    /// before begin_capture at every graph capture site that will run the
    /// padding path (allocation during capture is DriverError 900).
    /// cuda-oxide v0.5.0 defers every Allocation::drop free to a background
    /// retirement thread (1ms poll; cuMemFreeAsync on the allocation's
    /// stream). A free landing while that stream is CAPTURING fails with
    /// DriverError(1) and poisons the context for subsequent launches
    /// inside the capture -- moving-target failures (silu, attention, ...)
    /// depending on which launch reads the sticky error first (found via
    /// compute-sanitizer + the TEMPURA_NO_PREFILL_GRAPH bisect, 2026-11-08).
    /// No public drain API exists upstream; quiesce by syncing the stream
    /// (retirement-gating events complete) and letting the 1ms poll cycle
    /// drain. Cold path: capture happens once per shape.
    fn quiesce_retirement_before_capture(&self, stream: &Arc<cuda_core::Stream>) {
        let _ = stream.synchronize();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }

    fn ensure_attn_pad_buf(&self, m: usize) {
        let mut bufs = self.attn_pad_scratch.borrow_mut();
        if !bufs.contains_key(&m) {
            let stream = self.matmul.stream();
            let buf = Arc::new(
                api::zeros::<f32>(&[m, self.q_pad])
                    .sync_on(stream)
                    .expect("ensure_attn_pad_buf: zeros alloc failed"),
            );
            bufs.insert(m, buf);
        }
    }

    /// Pre-allocate the [m, h_pad] residual-add pad buffers for the decode
    /// path. MUST be called before begin_capture at every capture site that
    /// runs forward_decode_inner with h != h_pad (allocation during capture
    /// is DriverError 900 -- same class as ensure_attn_pad_buf).
    fn ensure_residual_pad_bufs(&self, m: usize) {
        for bufs in [
            &self.oproj_pad_scratch,
            &self.down_pad_scratch,
        ] {
            let mut bufs = bufs.borrow_mut();
            if !bufs.contains_key(&m) {
                let stream = self.matmul.stream();
                // Rank-1 flat: the consumer (add_device_scratch) partitions
                // its operands as flat [BLOCK] tiles.
                let buf = Arc::new(
                    api::zeros::<f32>(&[m * self.h_pad])
                        .sync_on(stream)
                        .expect("ensure_residual_pad_bufs: zeros alloc failed"),
                );
                bufs.insert(m, buf);
            }
        }
    }

    /// Capture-safe row padding for the decode path's residual-add operands
    /// (h -> h_pad, e.g. Qwen2.5 3584 -> 4096): cached zero-filled [m, h_pad]
    /// buffer + per-row D->D copies of the valid prefix. The pad tail is
    /// never written and stays zero across calls, so the residual add's
    /// h_pad-wide reads see exact zeros beyond h. Zero-copy clone when no
    /// padding is needed. Mirrors attn_out_to_oproj_device_m.
    fn pad_rows_device(
        &self,
        src: &Arc<Tensor<f32>>,
        valid_cols: usize,
        pad_cols: usize,
        m: usize,
        bufs: &RefCell<std::collections::HashMap<usize, Arc<Tensor<f32>>>>,
    ) -> Arc<Tensor<f32>> {
        if pad_cols == valid_cols {
            return src.clone();
        }
        let stream = self.matmul.stream();
        let padded: Arc<Tensor<f32>> = {
            let mut bufs = bufs.borrow_mut();
            match bufs.get(&m) {
                Some(buf) => buf.clone(),
                None => {
                    // Rank-1 flat [m * pad_cols]: the consumer
                    // (add_device_scratch) partitions rank-1 inputs.
                    let buf = Arc::new(
                        api::zeros::<f32>(&[m * pad_cols])
                            .sync_on(stream)
                            .expect("pad_rows_device: zeros alloc failed"),
                    );
                    bufs.insert(m, buf.clone());
                    buf
                }
            }
        };
        let src_base: CUdeviceptr = src.device_pointer().cu_deviceptr();
        let dst_base: CUdeviceptr = padded.device_pointer().cu_deviceptr();
        for r in 0..m {
            let src = src_base + (r * valid_cols * std::mem::size_of::<f32>()) as u64;
            let dst = dst_base + (r * pad_cols * std::mem::size_of::<f32>()) as u64;
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(dst, src, valid_cols, stream)
                    .expect("pad_rows_device: D->D copy failed");
            }
        }
        padded
    }

    fn attn_out_to_oproj_device_m(
        &self,
        attn_out: &Arc<Tensor<f32>>,
        q_dim: usize,
        q_pad: usize,
        m: usize,
    ) -> Arc<Tensor<f32>> {
        let stream = self.matmul.stream();
        if q_pad == q_dim {
            return attn_out
                .clone()
                .reshape(&[m, q_pad])
                .expect("attn_out_to_oproj_device: reshape failed")
                .into();
        }
        // Cached zero-filled padded buffer (pre-allocated at capture sites;
        // lazily created here for eager first calls); D->D copy each row's
        // valid prefix. The pad region beyond q_dim is never written and
        // stays zero across calls.
        let padded: Arc<Tensor<f32>> = {
            let mut bufs = self.attn_pad_scratch.borrow_mut();
            match bufs.get(&m) {
                Some(buf) => buf.clone(),
                None => {
                    let buf = Arc::new(
                        api::zeros::<f32>(&[m, q_pad])
                            .sync_on(stream)
                            .expect("attn_out_to_oproj_device: zeros alloc failed"),
                    );
                    bufs.insert(m, buf.clone());
                    buf
                }
            }
        };
        let src_base: CUdeviceptr = attn_out.device_pointer().cu_deviceptr();
        let dst_base: CUdeviceptr = padded.device_pointer().cu_deviceptr();
        for r in 0..m {
            let src = src_base + (r * q_dim * std::mem::size_of::<f32>()) as u64;
            let dst = dst_base + (r * q_pad * std::mem::size_of::<f32>()) as u64;
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(dst, src, q_dim, stream)
                    .expect("attn_out_to_oproj_device: D->D copy failed");
            }
        }
        padded
    }

    /// Device-to-device GEMM: `output[m, n] = a[m, k_pad] @ b[n, k_pad]^T`.
    ///
    /// The caller MUST ensure `a` has exactly `dw.k_pad` columns.  No download
    /// or re-padding is performed here -- the activation must already be padded.
    ///
    /// Falls back silently (returns a zero tensor) if the weight is absent.
    fn gemm_d2d(&self, a: &Arc<Tensor<f32>>, weight_name: &str, m: usize) -> Arc<Tensor<f32>> {
        // prism.hadamard: the folded-basis transform before the GEMM (same
        // hook as gemm_any_d2d_slot / lm_head_gemm). The hybrid lm_head and
        // the m=1 FFN gemms route through here -- dropping this hook (as
        // main's compile-fix 3f28060 did, and the mla merge carried) skips
        // the fold transform for every gemm_d2d consumer and wrecks the
        // Bonsai logits (the 2026-11-30 merge-regression round).
        let a_hd;
        let a = if self.hadamard.is_some() {
            a_hd = self.hd_prepare(a, weight_name, m);
            &a_hd
        } else {
            a
        };
        let dw = match self.device_weights.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                return Arc::new(
                    api::zeros::<f32>(&[m, 1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };
        self.matmul
            .forward_bt_device_to_device(a, &dw.tensor, m, dw.n, dw.k_pad)
            .expect("CutileGpuModel::gemm_d2d failed")
    }

    /// Pre-allocate decode output scratch buffers for each projection slot.
    ///
    /// Called once after construction.  Each slot holds a 1-D flat tensor of
    /// n elements (the projection output width for m=1 decode).  On the first
    /// decode forward pass these buffers are zeroed and reused via
    /// `forward_bt_d2d_into` instead of calling `api::zeros` per GEMM.
    fn preallocate_scratch(&self) {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;

        let stream = self.matmul.stream();
        let alloc = |n: usize| -> Option<Arc<Tensor<f32>>> {
            Some(Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(stream)
                    .expect("preallocate_scratch: device allocation failed"),
            ))
        };

        let mut pool = self.scratch.borrow_mut();
        // Gemma-4: slots sized by the per-layer MAXIMA (dual head dims,
        // per-layer FFN widths -- a shared-layer k/v slot is never used).
        let (q_dim_s, kv_dim_s, inter_s) = if self.config.gemma4.is_some() {
            let g4x = self.config.gemma4.as_ref().unwrap();
            let hd = g4x.head_dim_swa.max(g4x.head_dim_full);
            let inter = (0..cfg.num_layers)
                .map(|l| cfg.layer_ffn_size(l))
                .max()
                .unwrap_or(inter);
            (
                cfg.num_attention_heads * hd,
                cfg.num_kv_heads * hd,
                inter,
            )
        } else {
            (q_dim, kv_dim, inter)
        };
        pool[SLOT_Q] = alloc(q_dim_s);
        pool[SLOT_K] = alloc(kv_dim_s);
        pool[SLOT_V] = alloc(kv_dim_s);
        pool[SLOT_O] = alloc(h);
        pool[SLOT_GATE] = alloc(inter_s);
        pool[SLOT_UP] = alloc(inter_s);
        pool[SLOT_DOWN] = alloc(h);
        pool[SLOT_LOGITS] = alloc(vocab);
        let mut cap = [0usize; NUM_SLOTS];
        cap[SLOT_Q] = q_dim_s;
        cap[SLOT_K] = kv_dim_s;
        cap[SLOT_V] = kv_dim_s;
        cap[SLOT_O] = h;
        cap[SLOT_GATE] = inter_s;
        cap[SLOT_UP] = inter_s;
        cap[SLOT_DOWN] = h;
        cap[SLOT_LOGITS] = vocab;

        // Pre-allocate Q8_1 scratch for the oxide Q4K GEMV -- must happen before
        // any CUDA graph capture since device allocation on a capturing stream
        // is not permitted (CUDA error 900).
        // max_k = inter_pad (largest activation vector fed to any Q4K projection)
        // max_n = inter     (largest output of any Q4K projection, gate/up proj)
        drop(pool);
        *self.slot_capacity.borrow_mut() = cap;

        if let Some(ref oxide) = self.oxide_q4k_gemv {
            // Gemma-4: the per-layer MAX FFN width (double-wide MLPs on
            // KV-shared layers exceed cfg.intermediate_size).
            let max_k = if self.config.gemma4.is_some() {
                (0..cfg.num_layers)
                    .map(|l| next_pow2(cfg.layer_ffn_size(l).div_ceil(BK) * BK))
                    .max()
                    .unwrap_or(self.inter_pad)
            } else {
                self.inter_pad
            };
            let max_n = inter_s;
            if oxide.has_q8_path() {
                oxide
                    .pre_allocate_q8_scratch(max_k, max_n)
                    .expect("pre_allocate_q8_scratch failed");
            }
        }

        // Pre-allocate kpar output scratch for the Q6K sm120 kpar8 GEMV.
        // max_n = max(inter, vocab): inter is the largest layer output
        // (gate/up), vocab covers lm_head (quantized heads also dispatch
        // through the kpar path -- nsys 2026-10-29).
        if let Some(ref oxide) = self.oxide_q6k_gemv {
            if oxide.has_kpar() {
                oxide
                    .pre_allocate_kpar_output_scratch(inter_s.max(vocab))
                    .expect("oxide Q6K: pre_allocate_kpar_output_scratch failed");
            }
        }

        // TEMPURA_Q4K_BATCH_KERNEL=mma|streamk: pre-warm the m=1 batch-kernel
        // scratch (Q8_1 quantize + output buffers) BEFORE any CUDA graph
        // capture -- the m=1 graph route captures gemm_any_d2d_slot, and
        // device allocation on a capturing stream is CUDA error 900. The
        // output entries are keyed (slot, n, 1); we don't know the
        // slot->weight mapping here, so insert every Q4K weight's n under
        // every slot (a few MB of over-allocation, evaluation switch only).
        let sel = std::env::var("TEMPURA_Q4K_BATCH_KERNEL").unwrap_or_default();
        if sel == "mma" || sel == "streamk" {
            let mut pool = self.nograph.borrow_mut();
            for dw in self.device_weights_q4k.values() {
                let k = dw.k_blocks * Q4K_BLOCK_SIZE;
                pool.q4k_batch_qs.entry((k, 1)).or_insert_with(|| {
                    Arc::new(
                        api::zeros::<u32>(&[k / 4])
                            .sync_on(stream)
                            .expect("preallocate_scratch: q4k m1 batch qs"),
                    )
                });
                pool.q4k_batch_ds.entry((k, 1)).or_insert_with(|| {
                    Arc::new(
                        api::zeros::<u32>(&[k.div_ceil(32)])
                            .sync_on(stream)
                            .expect("preallocate_scratch: q4k m1 batch ds"),
                    )
                });
                for slot in SLOT_Q..=SLOT_LOGITS {
                    pool.gemm_out.entry((slot, dw.n, 1)).or_insert_with(|| {
                        Arc::new(
                            api::zeros::<f32>(&[dw.n])
                                .sync_on(stream)
                                .expect("preallocate_scratch: q4k m1 batch out"),
                        )
                    });
                }
            }
        }
    }

    /// Non-blocking variant of `gemm_d2d_slot`.
    ///
    /// Enqueues the GEMM kernel without waiting for it to finish. The caller
    /// MUST call `self.matmul.sync_stream()` before reading the result on the CPU.
    ///
    /// For the pooled decode path (m == 1) the pre-allocated scratch buffer is
    /// reclaimed exactly as in `gemm_d2d_slot`. Prefill (m > 1) or a pool miss
    /// falls back to the synchronous `forward_bt_device_to_device` path.
    ///
    /// # Safety
    ///
    /// The returned tensor's device memory is being written asynchronously. Do
    /// not read it on the CPU until the stream has been synced.
    unsafe fn submit_gemm_d2d_slot(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        slot: usize,
    ) -> Arc<Tensor<f32>> {
        let dw = match self.device_weights.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                return Arc::new(
                    api::zeros::<f32>(&[m, 1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };

        if m == 1 {
            let maybe_tensor = {
                let mut pool = self.scratch.borrow_mut();
                match pool[slot].take() {
                    Some(arc) => match Arc::try_unwrap(arc) {
                        Ok(tensor) => Some(tensor),
                        Err(arc_back) => {
                            pool[slot] = Some(arc_back);
                            None
                        }
                    },
                    None => None,
                }
            };

            if dw.k_pad % 128 == 0 {
                if let Some(tensor) = maybe_tensor {
                    // SAFETY: caller will sync_stream before any CPU read.
                    if let Ok(result) = unsafe {
                        self.matmul
                            .submit_gemv_coalesced_d2d_into(a, &dw.tensor, tensor, dw.n, dw.k_pad)
                    } {
                        self.scratch.borrow_mut()[slot] = Some(result.clone());
                        return result;
                    }
                }
            } else if let Some(tensor) = maybe_tensor {
                // k_pad not divisible by 128 -- use strided GEMV (async).
                if let Ok(result) = unsafe {
                    self.matmul
                        .submit_bt_d2d_into(a, &dw.tensor, tensor, m, dw.n, dw.k_pad)
                } {
                    self.scratch.borrow_mut()[slot] = Some(result.clone());
                    return result;
                }
            }
        }

        // Prefill (m > 1) or pool miss: fall back to the synchronous path.
        self.matmul
            .forward_bt_device_to_device(a, &dw.tensor, m, dw.n, dw.k_pad)
            .expect("submit_gemm_d2d_slot fallback failed")
    }

    /// Device-to-device GEMM/GEMV reusing a pre-allocated scratch buffer.
    ///
    /// For m == 1 (decode): uses `forward_gemv_d2d_into` / `forward_gemv_device_to_device`
    /// which dispatch through `cutile_gemv` -- a split-K kernel that avoids the
    /// ~500x MMA slowdown caused by hardware refusing BM=1 tiles.  Each block
    /// handles N_BLOCK_GEMV=64 output neurons via element-wise multiply +
    /// reduce_sum over [64x64] weight tiles, fully utilising warp-level vector
    /// lanes (~target: ~1 TFLOPS vs. ~1.8 GFLOPS scalar fallback).
    ///
    /// For m > 1 (prefill): uses `forward_bt_d2d_into` / `forward_bt_device_to_device`
    /// with the square BMxBN GEMM as before -- MMA is efficient for M >= 16.
    ///
    /// When the pool slot holds a uniquely-owned `Arc<Tensor<f32>>`, reclaims
    /// the tensor and reuses the device allocation.  Falls back to a fresh
    /// allocation if the Arc is shared or the slot is empty.
    /// lm_head dispatch: f32 device map first (unquantized heads -- BF16
    /// models), then the quant maps via `gemm_any_d2d_slot` (m=1 -> exact
    /// Q6K/Q4K kpar GEMV on the packed weights; m>1 -> MXFP4 tiled GEMM when
    /// the tiled copy exists, q6k batch GEMV otherwise).
    ///
    /// The m=1 quant path writes the shared kpar output scratch, NOT the
    /// caller's slot -- so the result is mirrored into `scratch[slot]` with a
    /// D2D copy (~0.5MB, captured inside the decode graph): the graph callers
    /// download logits from SLOT_LOGITS after the launch and must keep
    /// finding them there.
    fn lm_head_gemm(&self, a: &Arc<Tensor<f32>>, m: usize, slot: usize) -> Arc<Tensor<f32>> {
        // prism.hadamard: the (possibly tied, v2-folded) lm_head reads the
        // folded basis -- transform the input rows first (no-op without a
        // runtime; see hd_prepare).
        let a_hd;
        let a = if self.hadamard.is_some() {
            a_hd = self.hd_prepare(a, "lm_head.weight", m);
            &a_hd
        } else {
            a
        };
        if self.device_weights.contains_key("lm_head.weight") {
            if m == 1 {
                return self.gemm_d2d_slot(a, "lm_head.weight", 1, slot);
            }
            return self.gemm_d2d(a, "lm_head.weight", m);
        }
        let result = self.gemm_any_d2d_slot(a, "lm_head.weight", m, slot);
        if m == 1 {
            let dst = self.scratch.borrow()[slot].clone();
            match dst {
                Some(dst) => {
                    if dst.device_pointer().cu_deviceptr() != result.device_pointer().cu_deviceptr()
                    {
                        let n = result.size();
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                dst.device_pointer().cu_deviceptr(),
                                result.device_pointer().cu_deviceptr(),
                                n,
                                self.matmul.stream(),
                            )
                            .expect("lm_head_gemm: slot mirror D->D copy failed");
                        }
                    }
                }
                None => {
                    self.scratch.borrow_mut()[slot] = Some(result.clone());
                }
            }
        }
        result
    }

    fn gemm_d2d_slot(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        slot: usize,
    ) -> Arc<Tensor<f32>> {
        if std::env::var("TEMPURA_DEBUG_GEMV").is_ok() && weight_name.contains("lm_head") {
            eprintln!(
                "[gemv] {weight_name} m={m}: dw={:?} out_a_shape={:?}",
                self.device_weights.get(weight_name).map(|d| (d.n, d.k_pad)),
                a.shape()
            );
        }
        let dw = match self.device_weights.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                // Divergence hunter: a miss here silently zeroes the GEMM
                // (the 27B lm_head round). TEMPURA_DEBUG_GEMV lists which
                // maps hold the name.
                if std::env::var("TEMPURA_DEBUG_GEMV").is_ok() {
                    eprintln!(
                        "[gemv] {weight_name} m={m}: f32 MISS (q4k={} q6k={} q2={} mxfp4={})",
                        self.device_weights_q4k.contains_key(weight_name),
                        self.device_weights_q6k.contains_key(weight_name),
                        self.device_weights_q2.contains_key(weight_name),
                        self.device_weights_mxfp4_tiled.contains_key(weight_name),
                    );
                }
                return Arc::new(
                    api::zeros::<f32>(&[m, 1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };

        // Pooled path: try to reclaim the pre-allocated scratch tensor.
        // Decode (m == 1) ONLY -- the pool holds [n]-sized decode slots and
        // forward_*_into CONSUMES its `out` argument on failure. Prefill
        // consumers of gemm_d2d_slot (f32 weights, e.g. Phi's Q5K attention)
        // used to take the slot, fail the [m, n]-into on the [n]-sized
        // buffer, and drop the tensor -- draining the pool and starving the
        // decode CUDA graph's pooled GEMVs (DriverError 900 inside capture).
        let maybe_tensor = if m == 1 {
            let mut pool = self.scratch.borrow_mut();
            match pool[slot].take() {
                Some(arc) => match Arc::try_unwrap(arc) {
                    Ok(tensor) => Some(tensor),
                    Err(arc_back) => {
                        pool[slot] = Some(arc_back);
                        None
                    }
                },
                None => None,
            }
        } else {
            None
        };

        if m == 1 {
            // Decode: use coalesced GEMV kernel -- one program per output element,
            // loading BK=128 contiguous elements per iteration from one row of the
            // weight matrix. Falls back to the strided GEMV when k_pad is not
            // divisible by 128 (only for very small K values, uncommon in practice).
            let use_coalesced = dw.k_pad % 128 == 0;
            if use_coalesced {
                if let Some(tensor) = maybe_tensor {
                    match self
                        .matmul
                        .forward_gemv_coalesced_d2d_into(a, &dw.tensor, tensor, dw.n, dw.k_pad)
                    {
                        Ok(result) => {
                            self.scratch.borrow_mut()[slot] = Some(result.clone());
                            return result;
                        }
                        Err(e) => {
                            // The slot tensor was consumed by the failed call
                            // (out is moved); warmup_gemms pre-compiles every
                            // shape so this JIT-miss path should not fire --
                            // if it does, the allocating fallback below runs
                            // (legal eager, illegal inside capture).
                            if std::env::var("TEMPURA_DEBUG_F32_GEMV").is_ok() {
                                eprintln!(
                                    "[f32-gemv] {weight_name}: into-path failed (m=1 n={} \
                                     k_pad={} err {e:?}; falling back to the allocating variant)",
                                    dw.n, dw.k_pad
                                );
                            }
                        }
                    }
                } else if std::env::var("TEMPURA_DEBUG_F32_GEMV").is_ok() {
                    eprintln!("[f32-gemv] {weight_name}: pool miss (slot {slot})");
                }
                return self
                    .matmul
                    .forward_gemv_coalesced_d2d(a, &dw.tensor, dw.n, dw.k_pad)
                    .expect("CutileGpuModel::gemm_d2d_slot coalesced GEMV failed");
            }
            // k_pad not divisible by 128 -- fall back to strided GEMV.
            if let Some(tensor) = maybe_tensor {
                if let Ok(result) = self
                    .matmul
                    .forward_gemv_d2d_into(a, &dw.tensor, tensor, dw.n, dw.k_pad)
                {
                    self.scratch.borrow_mut()[slot] = Some(result.clone());
                    return result;
                }
            }
            return self
                .matmul
                .forward_gemv_device_to_device(a, &dw.tensor, dw.n, dw.k_pad)
                .expect("CutileGpuModel::gemm_d2d_slot GEMV failed");
        }

        // Prefill (m > 1): use square tiled GEMM (allocating -- the decode
        // slot pool is intentionally untouched, see maybe_tensor above).
        self.matmul
            .forward_bt_device_to_device(a, &dw.tensor, m, dw.n, dw.k_pad)
            .expect("CutileGpuModel::gemm_d2d_slot GEMM failed")
    }

    /// Device-to-device GEMV for Q2_0 quantized weights (decode, m=1 only).
    ///
    /// Uses the oxide-compiled warp-shuffle kernel when available; falls back
    /// to `cutile_q2_0_gemv` otherwise. Falls back silently to a zero tensor
    /// when the weight is absent in `device_weights_q2`.
    fn gemm_q2_d2d(&self, a: &Arc<Tensor<f32>>, weight_name: &str) -> Arc<Tensor<f32>> {
        let dw = match self.device_weights_q2.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                return Arc::new(
                    api::zeros::<f32>(&[1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };
        // normed_dev is rank-2 [seq_len, h_pad] from RMSNorm. The Q2_0 GEMV
        // kernel expects rank-1 x. Reshape [1, h_pad] -> [h_pad] as a zero-copy
        // metadata operation (no D->H->D round-trip). The kernel reads exactly
        // k_blocks * Q2_0_QK elements, which is <= h_pad; the padding is ignored.
        let a_flat = Arc::clone(a)
            .reshape(&[next_pow2(
                dw.k_blocks * tempura_kernels::cutile_quantized_gemm::Q2_0_QK,
            )])
            .expect("gemm_q2_d2d: reshape [1, stride] -> [stride] failed");
        // Prefer the oxide warp-shuffle kernel; fall back to cuTile.
        if let Some(oxide) = &self.oxide_q2_gemv {
            return oxide
                .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                .expect("OxideQ2Gemv::forward_d2d failed");
        }
        self.q2_gemv
            .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
            .expect("CutileGpuModel::gemm_q2_d2d failed")
    }

    /// Device-to-device GEMV for Q6_K quantized weights (decode, m=1 only).
    ///
    /// Dispatches `cutile_q6k_gemv` which dequantizes on-GPU. Falls back
    /// silently to a zero tensor when the weight is absent in `device_weights_q6k`.
    fn gemm_q6k_d2d(&self, a: &Arc<Tensor<f32>>, weight_name: &str) -> Arc<Tensor<f32>> {
        let dw = match self.device_weights_q6k.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                return Arc::new(
                    api::zeros::<f32>(&[1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };
        // Zero-copy reshape [1, h_pad] -> [h_pad]; kernel reads only k_blocks * Q6K_QK.
        let a_flat = Arc::clone(a)
            .reshape(&[next_pow2(
                dw.k_blocks * tempura_kernels::cutile_quantized_gemm::Q6K_QK,
            )])
            .expect("gemm_q6k_d2d: reshape [1, stride] -> [stride] failed");
        // Prefer kpar (v3, 8 warps/block -> 100% SM occupancy) when available,
        // else fall back to v2, then cuTile.
        if let Some(oxide) = &self.oxide_q6k_gemv {
            return oxide
                .forward_kpar_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                .expect("OxideQ6kGemv::forward_kpar_d2d failed");
        }
        self.q6k_gemv
            .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
            .expect("CutileGpuModel::gemm_q6k_d2d failed")
    }

    /// Device-to-device GEMV for Q4_K quantized weights (decode, m=1 only).
    ///
    /// Dispatches `cutile_q4k_gemv` which dequantizes on-GPU.  Falls back
    /// silently to a zero tensor when the weight is absent in `device_weights_q4k`.
    fn gemm_q4k_d2d(&self, a: &Arc<Tensor<f32>>, weight_name: &str) -> Arc<Tensor<f32>> {
        let dw = match self.device_weights_q4k.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                return Arc::new(
                    api::zeros::<f32>(&[1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };
        // Zero-copy reshape [1, h_pad] -> [h_pad]; kernel reads only k_blocks * Q4K_BLOCK_SIZE.
        let a_flat = Arc::clone(a)
            .reshape(&[next_pow2(dw.k_blocks * tempura_kernels::Q4K_BLOCK_SIZE)])
            .expect("gemm_q4k_d2d: reshape [1, stride] -> [stride] failed");
        // Prefer oxide with Q8_1 activation quantization (best perf), then v2, then cuTile.
        // For large projections (n >= 4096: Q proj, O proj), use the best kpar variant:
        //   - v4 (sm_120 PTX, native GGUF 36-u32): Blackwell (RTX 5090), 14% less DRAM
        //   - v3_kpar (sm_80 oxide PTX, repacked 42-u32): fallback for Ampere/Ada
        // When native format (uses_raw_gguf=true) is active, ALL Q4K tensors must use
        // kpar regardless of n size (the old q8/f32 paths use repacked 42-u32 format).
        if let Some(oxide) = &self.oxide_q4k_gemv {
            let min_kpar_n = if oxide.uses_raw_gguf { 0 } else { 4096 };
            if oxide.has_any_kpar() && dw.n >= min_kpar_n {
                return oxide
                    .forward_best_kpar_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                    .expect("OxideQ4kGemv::forward_best_kpar_d2d failed");
            }
            if oxide.has_q8_path() {
                return oxide
                    .forward_q8_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                    .expect("OxideQ4kGemv::forward_q8_d2d failed");
            }
            return oxide
                .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                .expect("OxideQ4kGemv::forward_d2d failed");
        }
        // The cuTile fallback consumes ONLY the repacked 42-u32 format;
        // raw-GGUF weights only exist when the oxide kernel is loaded
        // (same flag decided the upload format), so this path cannot see
        // them today -- the debug_assert keeps it that way (feeding raw
        // weights here reads OOB; see DeviceWeightQ4K::uses_raw_gguf).
        debug_assert!(
            !dw.uses_raw_gguf,
            "cuTile Q4K fallback cannot consume raw-GGUF weights"
        );
        self.q4k_gemv
            .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
            .expect("CutileGpuModel::gemm_q4k_d2d failed")
    }

    /// Device-to-device Q2_0 GEMV reusing a pre-allocated scratch buffer.
    ///
    /// When the pool slot holds a uniquely-owned `Arc<Tensor<f32>>`, reclaims
    /// the tensor and enqueues the kernel asynchronously (no blocking sync).
    /// Falls back to synchronous `forward_d2d` on a pool miss.
    ///
    /// Because all quantized GEMVs share the matmul CUDA stream, ordering with
    /// subsequent GPU operations (RoPE, etc.) on the same stream is guaranteed.
    /// CPU reads are gated by the first `sync_on` call that follows.
    fn gemm_q2_d2d_slot(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        slot: usize,
    ) -> Arc<Tensor<f32>> {
        let dw = match self.device_weights_q2.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                return Arc::new(
                    api::zeros::<f32>(&[1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };
        let a_flat = Arc::clone(a)
            .reshape(&[next_pow2(
                dw.k_blocks * tempura_kernels::cutile_quantized_gemm::Q2_0_QK,
            )])
            .expect("gemm_q2_d2d_slot: reshape failed");
        if std::env::var("TEMPURA_DEBUG_GEMV").is_ok() && weight_name.contains("lm_head") {
            eprintln!(
                "[gemv] q2 {weight_name}: dw.n={} k_blocks={} a_flat={} a_in_shape={:?}",
                dw.n,
                dw.k_blocks,
                a_flat.size(),
                a.shape()
            );
        }

        let maybe_tensor = {
            let mut pool = self.scratch.borrow_mut();
            match pool[slot].take() {
                Some(arc) => match Arc::try_unwrap(arc) {
                    Ok(tensor) => Some(tensor),
                    Err(arc_back) => {
                        pool[slot] = Some(arc_back);
                        None
                    }
                },
                None => None,
            }
        };

        if let Some(tensor) = maybe_tensor {
            // SAFETY: subsequent GPU ops on the same stream see the completed output
            // before any CPU read; the first sync_on on this stream provides the barrier.
            if let Some(oxide) = &self.oxide_q2_gemv {
                if let Ok(result) =
                    unsafe { oxide.submit_d2d_into(&a_flat, &dw.tensor, tensor, dw.n, dw.k_blocks) }
                {
                    self.scratch.borrow_mut()[slot] = Some(result.clone());
                    return result;
                }
            } else if let Ok(result) = unsafe {
                self.q2_gemv
                    .submit_d2d_into(&a_flat, &dw.tensor, tensor, dw.n, dw.k_blocks)
            } {
                self.scratch.borrow_mut()[slot] = Some(result.clone());
                return result;
            }
        }

        // Use oxide kernel if available (preferred for M=1 decode).
        if let Some(oxide) = &self.oxide_q2_gemv {
            return oxide
                .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                .expect("OxideQ2Gemv::forward_d2d failed in gemm_q2_d2d_slot");
        }

        // Use multi-output BN kernel when n is divisible by BN_GEMV: fewer programs,
        // better GPU utilisation.
        if dw.n % BN_GEMV == 0 {
            return self
                .q2_gemv
                .forward_d2d_bn(&a_flat, &dw.tensor, dw.n, dw.k_blocks, BN_GEMV)
                .expect("gemm_q2_d2d_slot (bn) failed");
        }

        self.q2_gemv
            .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
            .expect("gemm_q2_d2d_slot failed")
    }

    /// Device-to-device Q6_K GEMV reusing a pre-allocated scratch buffer.
    ///
    /// Same async-on-pool-hit / sync-on-miss strategy as `gemm_q2_d2d_slot`.
    fn gemm_q6k_d2d_slot(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        slot: usize,
    ) -> Arc<Tensor<f32>> {
        let dw = match self.device_weights_q6k.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                return Arc::new(
                    api::zeros::<f32>(&[1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };
        let a_flat = Arc::clone(a)
            .reshape(&[next_pow2(
                dw.k_blocks * tempura_kernels::cutile_quantized_gemm::Q6K_QK,
            )])
            .expect("gemm_q6k_d2d_slot: reshape failed");

        // Prefer kpar (sm120_mbar or dp4a_kpar8) for best throughput.
        // kpar allocates its own output, so it must be called outside graph capture.
        // For CUDA-graph-captured paths, the slot-hit below uses submit_kpar_d2d_into_on.
        // NOTE: this check MUST run before the pool take below -- taking the slot
        // and returning here leaked it (Q6K down_projs drained pool[SLOT_DOWN],
        // which the Q4K kpar path of a mixed-quant model then found empty).
        if let Some(oxide) = &self.oxide_q6k_gemv {
            if oxide.has_kpar() {
                return oxide
                    .forward_kpar_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                    .expect("OxideQ6kGemv::forward_kpar_d2d failed in gemm_q6k_d2d_slot");
            }
        }

        let maybe_tensor = {
            let mut pool = self.scratch.borrow_mut();
            match pool[slot].take() {
                Some(arc) => match Arc::try_unwrap(arc) {
                    Ok(tensor) => Some(tensor),
                    Err(arc_back) => {
                        pool[slot] = Some(arc_back);
                        None
                    }
                },
                None => None,
            }
        };

        let had_tensor = maybe_tensor.is_some();
        if let Some(tensor) = maybe_tensor {
            if let Some(oxide) = &self.oxide_q6k_gemv {
                if let Ok(result) =
                    unsafe { oxide.submit_d2d_into(&a_flat, &dw.tensor, tensor, dw.n, dw.k_blocks) }
                {
                    self.scratch.borrow_mut()[slot] = Some(result.clone());
                    return result;
                }
            } else if let Ok(result) = unsafe {
                self.q6k_gemv
                    .submit_d2d_into(&a_flat, &dw.tensor, tensor, dw.n, dw.k_blocks)
            } {
                self.scratch.borrow_mut()[slot] = Some(result.clone());
                return result;
            }
        }
        if had_tensor {
            eprintln!(
                "[slot-drain] q6k {weight_name}: slot {slot} submit failed, slot left empty"
            );
        }

        // Use oxide baseline if available (no kpar).
        if let Some(oxide) = &self.oxide_q6k_gemv {
            return oxide
                .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                .expect("OxideQ6kGemv::forward_d2d failed in gemm_q6k_d2d_slot");
        }

        if dw.n % BN_GEMV == 0 {
            return self
                .q6k_gemv
                .forward_d2d_bn(&a_flat, &dw.tensor, dw.n, dw.k_blocks, BN_GEMV)
                .expect("gemm_q6k_d2d_slot (bn) failed");
        }

        self.q6k_gemv
            .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
            .expect("gemm_q6k_d2d_slot failed")
    }

    /// Device-to-device Q4_K GEMV reusing a pre-allocated scratch buffer.
    ///
    /// Same async-on-pool-hit / sync-on-miss strategy as `gemm_q2_d2d_slot`.
    fn gemm_q4k_d2d_slot(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        slot: usize,
    ) -> Arc<Tensor<f32>> {
        let dw = match self.device_weights_q4k.get(weight_name) {
            Some(d) => d,
            None => {
                let stream = self.matmul.stream();
                return Arc::new(
                    api::zeros::<f32>(&[1])
                        .sync_on(stream)
                        .expect("zeros failed"),
                );
            }
        };
        let a_flat = Arc::clone(a)
            .reshape(&[next_pow2(dw.k_blocks * tempura_kernels::Q4K_BLOCK_SIZE)])
            .expect("gemm_q4k_d2d_slot: reshape failed");

        // Q8 kpar path: quantize + kpar GEMV into the PER-SLOT output tensor.
        // The previous shared-scratch output (forward_best_kpar_d2d) made
        // consecutive GEMV outputs ALIAS: gate and up both wrote q8_out_scratch,
        // so the silu read silu(up)*up with gate's values clobbered (found via
        // bench-batch fresh-cache replay + per-op bits_sum diffing).
        //
        // The pool Arc is borrowed, never taken: the slot's device memory is
        // reused every call (stream-ordered writes make this safe) and callers
        // get clones. This cannot miss, so the fresh-allocation fallback below
        // is unreachable during CUDA graph capture (a sync alloc there is a
        // hard error).
        if let Some(oxide) = &self.oxide_q4k_gemv {
            let min_kpar_n = if oxide.uses_raw_gguf { 0 } else { 4096 };
            if oxide.has_any_kpar() && dw.n >= min_kpar_n {
                let slot_arc = self.scratch.borrow()[slot].clone();
                if let Some(slot_arc) = slot_arc {
                    let submitted = unsafe {
                        if oxide.uses_raw_gguf {
                            oxide.submit_sm120_kpar_into_slot(
                                &a_flat,
                                &dw.tensor,
                                &slot_arc,
                                dw.n,
                                dw.k_blocks,
                            )
                        } else {
                            oxide.submit_dp4a_kpar_into_slot(
                                &a_flat,
                                &dw.tensor,
                                &slot_arc,
                                dw.n,
                                dw.k_blocks,
                            )
                        }
                    };
                    match submitted {
                        Ok(result) => return result,
                        Err(e) => panic!(
                            "gemm_q4k_d2d_slot: kpar submit failed for {weight_name} \
                             (n={}, k_blocks={}): {e}",
                            dw.n, dw.k_blocks
                        ),
                    }
                } else {
                    // Pool slot empty (drained by a failed slot submit
                    // somewhere upstream -- forward_*_into CONSUMES its out
                    // argument on failure and the slot is never restored).
                    // SELF-HEAL: allocate a fresh buffer and put it back in
                    // the pool (the drained buffer was consumed by a FAILED
                    // launch, so nothing still writes through it). Found on
                    // the gemma-4 decode path after ~3 ppl chunks.
                    eprintln!(
                        "[g4-slot-heal] gemm_q4k_d2d_slot: pool slot {slot} empty for \
                         {weight_name} (n={}); reallocating",
                        dw.n
                    );
                    let stream = self.matmul.stream();
                    let heal_n = self.slot_capacity.borrow()[slot].max(dw.n);
                    let fresh = Arc::new(
                        api::zeros::<f32>(&[heal_n])
                            .sync_on(stream)
                            .expect("gemm_q4k_d2d_slot: slot heal alloc failed"),
                    );
                    self.scratch.borrow_mut()[slot] = Some(fresh.clone());
                    let submitted = unsafe {
                        if oxide.uses_raw_gguf {
                            oxide.submit_sm120_kpar_into_slot(
                                &a_flat,
                                &dw.tensor,
                                &fresh,
                                dw.n,
                                dw.k_blocks,
                            )
                        } else {
                            oxide.submit_dp4a_kpar_into_slot(
                                &a_flat,
                                &dw.tensor,
                                &fresh,
                                dw.n,
                                dw.k_blocks,
                            )
                        }
                    };
                    match submitted {
                        Ok(result) => return result,
                        Err(e) => panic!(
                            "gemm_q4k_d2d_slot: kpar submit failed for {weight_name} \
                             (n={}, k_blocks={}): {e}",
                            dw.n, dw.k_blocks
                        ),
                    }
                }
            }
            if oxide.has_q8_path() {
                return oxide
                    .forward_q8_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                    .expect("OxideQ4kGemv::forward_q8_d2d failed in gemm_q4k_d2d_slot");
            }
        }

        let maybe_tensor = {
            let mut pool = self.scratch.borrow_mut();
            match pool[slot].take() {
                Some(arc) => match Arc::try_unwrap(arc) {
                    Ok(tensor) => Some(tensor),
                    Err(arc_back) => {
                        pool[slot] = Some(arc_back);
                        None
                    }
                },
                None => None,
            }
        };

        let had_tensor = maybe_tensor.is_some();
        if let Some(tensor) = maybe_tensor {
            if let Some(oxide) = &self.oxide_q4k_gemv {
                if let Ok(result) =
                    unsafe { oxide.submit_d2d_into(&a_flat, &dw.tensor, tensor, dw.n, dw.k_blocks) }
                {
                    self.scratch.borrow_mut()[slot] = Some(result.clone());
                    return result;
                }
            } else if let Ok(result) = unsafe {
                self.q4k_gemv
                    .submit_d2d_into(&a_flat, &dw.tensor, tensor, dw.n, dw.k_blocks)
            } {
                self.scratch.borrow_mut()[slot] = Some(result.clone());
                return result;
            }
        }
        if had_tensor {
            eprintln!(
                "[slot-drain] q4k {weight_name}: slot {slot} submit failed, slot left empty"
            );
        }

        // Use oxide f32 kernel if available.
        if let Some(oxide) = &self.oxide_q4k_gemv {
            return oxide
                .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                .expect("OxideQ4kGemv::forward_d2d failed in gemm_q4k_d2d_slot");
        }

        if dw.n % BN_GEMV == 0 {
            return self
                .q4k_gemv
                .forward_d2d_bn(&a_flat, &dw.tensor, dw.n, dw.k_blocks, BN_GEMV)
                .expect("gemm_q4k_d2d_slot (bn) failed");
        }

        self.q4k_gemv
            .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
            .expect("gemm_q4k_d2d_slot failed")
    }

    /// In-place QKV bias add (Qwen2/Phi-family): adds the pre-uploaded bias
    /// to the projection output slot via cutile_bias_add_rows. Takes the
    /// pool's reference so `x` is uniquely owned for the partition, then
    /// restores the pool. No allocation -- CUDA-graph capture safe. The
    /// bias column count is the row width (one program per row).
    fn apply_qkv_bias(
        &self,
        x: Arc<Tensor<f32>>,
        bias_name: &str,
        slot: usize,
    ) -> Arc<Tensor<f32>> {
        let Some(bias) = self.qkv_biases.get(bias_name).cloned() else {
            return x;
        };
        let cols = bias.size();
        // Take the pool's reference so x is uniquely owned.
        let mut pooled = self.scratch.borrow_mut()[slot].take();
        // The slot-pool lifecycle (decode GEMVs) writes the projection into
        // the pooled slot tensor and returns a CLONE -- x and pooled are the
        // same allocation with refcount 2, so try_unwrap(x) alone always
        // fails and the bias would be silently skipped. Dropping the pooled
        // reference when it aliases x leaves x uniquely owned; the tensor's
        // device address is unchanged and it goes back into the pool below.
        if pooled.as_ref().is_some_and(|p| Arc::ptr_eq(p, &x)) {
            pooled = None;
        }
        if std::env::var("TEMPURA_DEBUG_QKV_BIAS").is_ok() {
            eprintln!(
                "[qkv-bias] {bias_name}: x.size={} cols={} pooled={}",
                x.size(),
                cols,
                pooled.is_some()
            );
        }
        match Arc::try_unwrap(x) {
            Ok(tensor) => {
                if std::env::var("TEMPURA_DEBUG_QKV_BIAS").is_ok() {
                    eprintln!("[qkv-bias] {bias_name}: UNWRAP OK, applying");
                }
                if tensor.size() % cols != 0 || tensor.size() == 0 {
                    // Unexpected shape -- restore and skip rather than guess.
                    let arc = Arc::new(tensor);
                    self.scratch.borrow_mut()[slot] = pooled.or(Some(arc.clone()));
                    return arc;
                }
                // cutile tile dims must be powers of two: Qwen2's q bias is
                // 3584 = 2^9 * 7 wide, so partitioning by [cols] (the
                // original one-program-per-row kernel) panics. Tile with
                // B = largest pow2 divisor of cols (clamped to 512) and
                // TPR = cols / B tiles per row; b always divides cols
                // exactly, so no masking is needed.
                let b = (cols & cols.wrapping_neg()).min(512);
                let tpr = cols / b;
                let out_part = tensor.partition([b]);
                let (out_part, _) = unsafe {
                    tempura_kernels::cutile_elementwise::kernels::cutile_bias_add_rows_tiled(
                        out_part,
                        bias,
                    )
                    .generics(vec![b.to_string(), tpr.to_string()])
                    .async_on(self.matmul.stream())
                    .expect("apply_qkv_bias: kernel launch failed")
                };
                let arc = Arc::new(out_part.unpartition());
                let mut pool = self.scratch.borrow_mut();
                if pool[slot].is_none() {
                    pool[slot] = Some(arc.clone());
                }
                arc
            }
            Err(x) => {
                // Pool held a non-aliasing reference we could not take;
                // restore it (or keep the slot populated so a later captured
                // step does not allocate) and skip the bias.
                if let Some(p) = pooled {
                    self.scratch.borrow_mut()[slot] = Some(p);
                } else {
                    self.scratch.borrow_mut()[slot] = Some(x.clone());
                }
                x
            }
        }
    }

    /// Dispatch Q, K, V projections with multi-stream concurrency for decode (seq_len=1).
    ///
    /// When oxide GEMVs are available for the weight format and seq_len==1, K and V
    /// are dispatched on `stream_kv` concurrently with Q on `stream_main`, connected by
    /// CUDA events (fork after normed_dev, join before RoPE).  This lets K [kv_dim x h]
    /// and V [kv_dim x h] hide behind Q [q_dim x h] on the GPU.
    ///
    /// K and V use the oxide f32 GEMV (not the Q8 dp4a path) so each writes into its own
    /// pre-allocated slot (SLOT_K / SLOT_V) without touching the Q8 shared scratch buffer
    /// that Q may be using on stream_main simultaneously.
    ///
    /// Falls back to the sequential path when oxide GEMVs are unavailable or seq_len > 1.
    fn dispatch_qkv_multistream(
        &self,
        normed: &Arc<Tensor<f32>>,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        seq_len: usize,
    ) -> (Arc<Tensor<f32>>, Arc<Tensor<f32>>, Arc<Tensor<f32>>) {
        // Multi-stream path: oxide f32 GEMV available for Q4K, Q6K, or Q2 K/V weights.
        // TEMPURA_NO_MULTISTREAM=1 bisects the stream_kv fork/join off (decode
        // numerics debugging -- see bench-quality / bench-decode-ops).
        // PooledM1 (serving m=1 graph route) also takes it: the KV-stream
        // submits use the SAME kernels as the generic path's main-stream
        // dispatch (Q4K: kpar_dispatch.cu_fn + the same q8 quantize kernel,
        // separate scratch; Q6K: the same select_kpar_fn) -- deterministic
        // kernels, so only the stream differs, not the output bits.
        if seq_len == 1 && std::env::var("TEMPURA_NO_MULTISTREAM").as_deref() != Ok("1") {
            // TEMPURA_Q4K_BATCH_KERNEL=mma|streamk: skip the KV-stream fork.
            // The fork's K/V submissions (dispatch_kv_on_stream) use the
            // per-row kpar kernels on stream_kv; routing m=1 through the
            // tensor-core batch kernels instead requires ALL m=1 projections
            // (Q included) to go through gemm_any_d2d_slot's m=1 batch arm on
            // stream_main -- uniform numerics with the m>=2 batch path (the
            // composition-invariance contract). The fork is a latency
            // optimization only; re-introducing it under this selector needs
            // a stream-parameterized batch wrapper.
            let sel = std::env::var("TEMPURA_Q4K_BATCH_KERNEL").unwrap_or_default();
            let batch_routed = sel == "mma" || sel == "streamk";
            let has_q4k_kv = self.oxide_q4k_gemv.is_some()
                && (self.device_weights_q4k.contains_key(k_name)
                    || self.device_weights_q6k.contains_key(k_name)
                    || self.device_weights_q2.contains_key(k_name));

            if has_q4k_kv && !batch_routed {
                return self.dispatch_qkv_oxide_multistream(normed, q_name, k_name, v_name);
            }
        }

        // Sequential fallback (prefill, cuTile-only, or f32 weights).
        let q_dev = self.gemm_any_d2d_slot(normed, q_name, seq_len, SLOT_Q);
        let k_dev = self.gemm_any_d2d_slot(normed, k_name, seq_len, SLOT_K);
        let v_dev = self.gemm_any_d2d_slot(normed, v_name, seq_len, SLOT_V);
        // QKV biases (Qwen2/Phi): added on the main stream, before rope.
        let bias_of = |w: &str| format!("{}.bias", w.strip_suffix(".weight").unwrap_or(w));
        let q_dev = self.apply_qkv_bias(q_dev, &bias_of(q_name), SLOT_Q);
        let k_dev = self.apply_qkv_bias(k_dev, &bias_of(k_name), SLOT_K);
        let v_dev = self.apply_qkv_bias(v_dev, &bias_of(v_name), SLOT_V);
        (q_dev, k_dev, v_dev)
    }

    /// Inner multi-stream QKV dispatch: fork stream_kv for K/V, Q on stream_main.
    ///
    /// Called only when oxide f32 GEMVs are confirmed available for K/V weights.
    fn dispatch_qkv_oxide_multistream(
        &self,
        normed: &Arc<Tensor<f32>>,
        q_name: &str,
        k_name: &str,
        v_name: &str,
    ) -> (Arc<Tensor<f32>>, Arc<Tensor<f32>>, Arc<Tensor<f32>>) {
        // Fork: normed_dev is ready on stream_main. Record a fork event and have
        // stream_kv wait on it so the GPU graph includes a dependency edge.
        self.event_fork
            .record(&self.matmul.stream())
            .expect("event_fork record failed");
        self.stream_kv
            .wait_event(&self.event_fork)
            .expect("stream_kv wait_event(fork) failed");

        // -- K on stream_kv -----------------------------------------------------
        let cu_kv = self.stream_kv.cu_stream();
        let k_dev = self.dispatch_kv_on_stream(normed, k_name, SLOT_K, cu_kv);
        let v_dev = self.dispatch_kv_on_stream(normed, v_name, SLOT_V, cu_kv);

        // -- Q on stream_main (normal path, may use Q8 dp4a) --------------------
        let q_dev = self.gemm_any_d2d_slot(normed, q_name, 1, SLOT_Q);

        // Join: stream_main waits for K and V to complete before RoPE.
        self.event_kv_done
            .record(&self.stream_kv)
            .expect("event_kv_done record failed");
        self.matmul
            .stream()
            .wait_event(&self.event_kv_done)
            .expect("stream_main wait_event(kv_done) failed");

        // QKV biases (Qwen2/Phi): the join above orders the K/V GEMVs, so
        // adding on the main stream here is race-free.
        let bias_of = |w: &str| format!("{}.bias", w.strip_suffix(".weight").unwrap_or(w));
        let q_dev = self.apply_qkv_bias(q_dev, &bias_of(q_name), SLOT_Q);
        let k_dev = self.apply_qkv_bias(k_dev, &bias_of(k_name), SLOT_K);
        let v_dev = self.apply_qkv_bias(v_dev, &bias_of(v_name), SLOT_V);
        (q_dev, k_dev, v_dev)
    }

    /// Dispatch a single K or V GEMV on `cu_stream` using the oxide f32 kernel.
    ///
    /// Takes the pre-allocated slot tensor, submits the GEMV into it, puts it
    /// back in the pool, and returns a clone of the Arc -- identical lifecycle to
    /// `gemm_q4k_d2d_slot` but on an explicit stream instead of `self.stream`.
    ///
    /// # Safety
    /// `cu_stream` must be a valid CUstream that outlives this call (it is captured
    /// into the CUDA graph, so it lives as long as the graph does).
    fn dispatch_kv_on_stream(
        &self,
        normed: &Arc<Tensor<f32>>,
        weight_name: &str,
        slot: usize,
        cu_stream: cuda_core::sys::CUstream,
    ) -> Arc<Tensor<f32>> {
        // Q4K path.
        if let Some(dw) = self.device_weights_q4k.get(weight_name) {
            if let Some(oxide) = &self.oxide_q4k_gemv {
                let a_flat = Arc::clone(normed)
                    .reshape(&[next_pow2(dw.k_blocks * tempura_kernels::Q4K_BLOCK_SIZE)])
                    .expect("dispatch_kv_on_stream: Q4K reshape failed");
                let maybe_tensor = {
                    let mut pool = self.scratch.borrow_mut();
                    pool[slot].take().and_then(|arc| Arc::try_unwrap(arc).ok())
                };
                if let Some(tensor) = maybe_tensor {
                    // Native format: use sm120_kpar with per-KV-stream Q8_1 scratch.
                    // This avoids the data race with Q's Q8 scratch on stream_main.
                    if oxide.uses_raw_gguf && oxide.has_sm120_kpar() {
                        if let Ok(result) = unsafe {
                            oxide.submit_sm120_kpar_kv_into_slot(
                                &a_flat,
                                &dw.tensor,
                                tensor,
                                dw.n,
                                dw.k_blocks,
                                cu_stream,
                            )
                        } {
                            self.scratch.borrow_mut()[slot] = Some(result.clone());
                            return result;
                        }
                        // sm120_kpar failed -- fall through to pool-miss path below.
                    } else {
                        // Repacked format: use the basic f32 GEMV (reads 42-u32).
                        if let Ok(result) = unsafe {
                            oxide.submit_d2d_into_on(
                                &a_flat,
                                &dw.tensor,
                                tensor,
                                dw.n,
                                dw.k_blocks,
                                cu_stream,
                            )
                        } {
                            self.scratch.borrow_mut()[slot] = Some(result.clone());
                            return result;
                        }
                    }
                }
                // Pool miss or submit failed: synchronous fallback (not during graph capture).
                let result = oxide
                    .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                    .expect("dispatch_kv_on_stream: Q4K forward_d2d failed");
                return result;
            }
        }

        // Q6K path.
        if let Some(dw) = self.device_weights_q6k.get(weight_name) {
            if let Some(oxide) = &self.oxide_q6k_gemv {
                let a_flat = Arc::clone(normed)
                    .reshape(&[next_pow2(dw.k_blocks * Q6K_QK)])
                    .expect("dispatch_kv_on_stream: Q6K reshape failed");
                let maybe_tensor = {
                    let mut pool = self.scratch.borrow_mut();
                    pool[slot].take().and_then(|arc| Arc::try_unwrap(arc).ok())
                };
                if let Some(tensor) = maybe_tensor {
                    // kpar (sm120 dual-block preferred) into the caller's slot
                    // tensor on THIS stream: the q6k kpar kernels read f32
                    // activations directly and keep no shared scratch (unlike
                    // the Q4K kpar's Q8 state), so this is safe on the private
                    // KV stream and during graph capture. The dp4a baseline
                    // this replaces ran [1024,4096] at ~280 GB/s.
                    if let Ok(result) = unsafe {
                        oxide.submit_kpar_d2d_into_on(
                            &a_flat,
                            &dw.tensor,
                            tensor,
                            dw.n,
                            dw.k_blocks,
                            cu_stream,
                        )
                    } {
                        self.scratch.borrow_mut()[slot] = Some(result.clone());
                        return result;
                    }
                }
                return oxide
                    .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                    .expect("dispatch_kv_on_stream: Q6K forward_d2d failed");
            }
        }

        // Q2 path.
        if let Some(dw) = self.device_weights_q2.get(weight_name) {
            if let Some(oxide) = &self.oxide_q2_gemv {
                let a_flat = Arc::clone(normed)
                    .reshape(&[next_pow2(dw.k_blocks * Q2_0_QK)])
                    .expect("dispatch_kv_on_stream: Q2 reshape failed");
                let maybe_tensor = {
                    let mut pool = self.scratch.borrow_mut();
                    pool[slot].take().and_then(|arc| Arc::try_unwrap(arc).ok())
                };
                if let Some(tensor) = maybe_tensor {
                    if let Ok(result) = unsafe {
                        oxide.submit_d2d_into_on(
                            &a_flat,
                            &dw.tensor,
                            tensor,
                            dw.n,
                            dw.k_blocks,
                            cu_stream,
                        )
                    } {
                        self.scratch.borrow_mut()[slot] = Some(result.clone());
                        return result;
                    }
                }
                return oxide
                    .forward_d2d(&a_flat, &dw.tensor, dw.n, dw.k_blocks)
                    .expect("dispatch_kv_on_stream: Q2 forward_d2d failed");
            }
        }

        // Fallback: f32 or cuTile-only -- sequential on stream_main.
        self.gemm_any_d2d_slot(normed, weight_name, 1, slot)
    }

    /// Unified GEMV/GEMM that transparently selects Q4_K, Q6_K, Q2_0 (decode only), or f32.
    ///
    /// For m == 1: checks `device_weights_q4k` first, then `device_weights_q6k`,
    /// then `device_weights_q2`, then falls through to `gemm_d2d_slot` for f32 weights.
    /// Batched GEMM for M > 1 using M sequential GPU GEMVs -- keeps quantized weights
    /// GPU-resident instead of downloading to CPU. Each row of `a` is fed to the
    /// M=1 GEMV path; results are D->D-concatenated into an [m, n] output.
    ///
    /// `row_stride` is the number of f32 elements between consecutive rows in `a`.
    fn gemm_any_d2d_batch(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        row_stride: usize, // elements per row in `a`
        slot: usize,
    ) -> Arc<Tensor<f32>> {
        let stream = self.matmul.stream();

        // For f32 weights there is no PCIe bottleneck -- use the existing slot path.
        let is_q4k = self.device_weights_q4k.contains_key(weight_name);
        let is_q6k = self.device_weights_q6k.contains_key(weight_name);
        let is_q2 = self.device_weights_q2.contains_key(weight_name);
        if !is_q4k && !is_q6k && !is_q2 && m == 1 {
            return self.gemm_any_d2d_slot(a, weight_name, m, slot);
        }

        // Output width for this weight.
        let n = if is_q4k {
            self.device_weights_q4k
                .get(weight_name)
                .map(|dw| dw.n)
                .unwrap_or(0)
        } else if is_q6k {
            self.device_weights_q6k
                .get(weight_name)
                .map(|dw| dw.n)
                .unwrap_or(0)
        } else if is_q2 {
            self.device_weights_q2
                .get(weight_name)
                .map(|dw| dw.n)
                .unwrap_or(0)
        } else {
            // f32 weight at m > 1: falls through to the pooled per-row
            // loop below -- the same coalesced GEMV per row as the m=1
            // route (bit-identical per row, unlike the tiled prefill GEMM
            // this path used to take) into pooled buffers, so a CUDA-graph
            // capture allocates nothing. The OLD early return to
            // gemm_any_d2d_slot dispatched the ALLOCATING tiled GEMM at
            // m > 1: eager-legal, but a DriverError 900 panic inside a
            // capture (found by the Llama-3.2-1B draft's f32 lm_head on
            // the m>=2 ragged-graph route).
            self.device_weights
                .get(weight_name)
                .map(|dw| dw.n)
                .unwrap_or(0)
        };

        // f32 weight at m > 1 (e.g. the Llama-3.2-1B draft's lm_head, 47%
        // of that model's bytes): one POOLED tiled GEMM reads the weight
        // matrix ONCE for all m rows -- the per-row loop below re-reads it
        // m times (at m=6 that is ~5 GB of avoidable traffic per draft
        // step).  Numerics note: the tiled GEMM is a different sum-order
        // class than the m=1 slot GEMV; that is acceptable HERE because
        // the only current m > 1 f32 batch consumer is the SPEC DRAFT
        // (draft numerics influence acceptance length, never the emitted
        // tokens) -- no current target model has an f32 weight on the
        // batch path.  Falls back to the per-row loop when the pooled
        // buffer cannot be reclaimed or the GEMM rejects it.
        if !is_q4k && !is_q6k && !is_q2 && m > 1 {
            let dw = self.device_weights.get(weight_name).unwrap();
            let pooled: Option<Tensor<f32>> = {
                let mut pool = self.nograph.borrow_mut();
                match pool.gemm_out.remove(&(slot, n, m)) {
                    Some(arc) => match Arc::try_unwrap(arc) {
                        Ok(t) => Some(t),
                        Err(arc_back) => {
                            pool.gemm_out.insert((slot, n, m), arc_back);
                            None
                        }
                    },
                    None => None,
                }
            };
            if let Some(out_t) = pooled {
                match self
                    .matmul
                    .forward_bt_d2d_into(a, &dw.tensor, out_t, m, n, dw.k_pad)
                {
                    Ok(result) => {
                        let mut pool = self.nograph.borrow_mut();
                        pool.gemm_out.insert((slot, n, m), result.clone());
                        return result;
                    }
                    Err(_) => {
                        // out_t was consumed by the failed call; the next
                        // call re-allocates the pooled buffer.  This step
                        // falls through to the per-row loop.
                    }
                }
            }
        }

        // sm_120 batch Q4K kernel: NOT dispatched here (removed 2026-11-15).
        // The PTX is M=2 hardcoded (07f74ce guarded m!=2), but even at
        // m==2 its numerics differ from the per-row GEMVs every other m
        // uses -- reintroducing batch-COMPOSITION dependence (a session's
        // logits changed depending on whether its tick happened to be
        // m==2; found by the 6-client A/B failing on main post-07f74ce,
        // run-A varying across restarts).  The kernel remains in use by
        // the equal-position CUDA-graph paths, where the captured
        // composition is fixed per graph.  TEMPURA_NO_SM120_Q4K_BATCH=1
        // is now a no-op for this path, kept for compatibility.

        // sm_120 batch Q4K kernel history: the original sm120_batch PTX is
        // M=2-harcoded and was removed from this path 2026-11-15 (231f6df --
        // m-dependent numerics broke the 6-client A/B). The stream-K and
        // MMA batch kernels were then evaluated here 2026-11-16 and REJECTED:
        // bench-probe-q4k-batch showed both misparse the Q4K sub-block
        // nibble/scale layout (12-31% rel error vs the validated per-row
        // kpar8 GEMV on random data; NaN/determinism checks cannot catch
        // this -- the mxf4-gemv lesson). They are now disabled at the
        // has_* level. TEMPURA_NO_SM120_Q4K_BATCH / TEMPURA_NO_MMA_BATCH /
        // TEMPURA_NO_STREAMK_BATCH are no-ops for this path, kept for
        // compatibility.

        // Q4K batch kpar8: reads the weight matrix ONCE for all m rows (the
        // per-row fallback below re-reads the full weight matrix per request
        // -- at m=6 that was ~29 GB/step of weight traffic and ~25 ms of the
        // 31 ms step). The kernel replicates the per-row kpar8 warp
        // structure verbatim with an m-loop, so every output row is
        // BIT-IDENTICAL to running the per-row GEMV on that row alone
        // (bench-probe-q4k-batch: bit-exact on random data at m in
        // {1,2,4,6} across all projection shapes): composition-invariant at
        // any m, and m-uniform by construction (every m >= 2 dispatches it
        // for every Q4K weight; batches larger than the kernel's 16-row smem
        // capacity chunk over row windows with identical per-row math).
        // m == 1 keeps the direct per-row kpar GEMV: VERIFIED bit-identical
        // to the batch kernel at m=1, so this m-dependent DISPATCH introduces
        // no m-dependent NUMERICS (the one case constraint 1 allows -- and
        // the per-row launch is ~7 us faster at m=1: no batch smem/local
        // overhead).
        //
        // Guards: uses_raw_gguf (the kernel parses the native 36-u32 GGUF
        // block layout). TEMPURA_NO_SM120_KPAR_BATCH=1 bisects back to the
        // per-row GEMVs.
        let use_q4k_kpar_batch = is_q4k
            && m >= 2
            && std::env::var("TEMPURA_NO_SM120_KPAR_BATCH").as_deref() != Ok("1")
            && self
                .oxide_q4k_gemv
                .as_ref()
                .map(|o| o.uses_raw_gguf && o.has_sm120_kpar_batch())
                .unwrap_or(false);
        if use_q4k_kpar_batch {
            let dw = self.device_weights_q4k.get(weight_name).unwrap();
            let k = dw.k_blocks * Q4K_BLOCK_SIZE;
            // Compact row-major [m, k] activation: the Q8_1 quantize kernel
            // reads a flat [m * k] tensor. When row_stride == k the caller's
            // tensor is already compact (h_pad == h geometry); pad tails in
            // `a` (row_stride > k) are repacked via D->D row copies.
            let act: Arc<Tensor<f32>> = if a.size() == m * k {
                a.clone()
            } else {
                let compact = {
                    let mut pool = self.nograph.borrow_mut();
                    pool.q4k_batch_act
                        .entry((slot, k, m))
                        .or_insert_with(|| {
                            Arc::new(
                                api::zeros::<f32>(&[m * k])
                                    .sync_on(stream)
                                    .expect("gemm_any_d2d_batch: q4k batch act alloc"),
                            )
                        })
                        .clone()
                };
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            compact.device_pointer().cu_deviceptr() + (r * k * 4) as u64,
                            a.device_pointer().cu_deviceptr() + (r * row_stride * 4) as u64,
                            k,
                            stream,
                        )
                        .expect("gemm_any_d2d_batch: q4k batch act compact D->D");
                    }
                }
                compact
            };
            // Output [m, n]: same cached buffer the per-row path uses. Safe
            // to reuse -- the kernel fully overwrites rows [0, m) x [0, n)
            // (one block per output neuron, direct st.global writes).
            let out: Arc<Tensor<f32>> = {
                let mut pool = self.nograph.borrow_mut();
                match pool.gemm_out.get(&(slot, n, m)) {
                    Some(buf) => buf.clone(),
                    None => {
                        let buf = Arc::new(
                            api::zeros::<f32>(&[m * n])
                                .sync_on(stream)
                                .expect("gemm_any_d2d_batch: output alloc"),
                        );
                        pool.gemm_out.insert((slot, n, m), buf.clone());
                        buf
                    }
                }
            };
            let oxide = self.oxide_q4k_gemv.as_ref().unwrap();
            // Q8_1 scratch for the chunk's rows (kernel capacity 16; the
            // quantize kernel writes exactly rows * k elements).
            let chunk_rows_max = m.min(16);
            let (x_qs, x_ds) = {
                let mut pool = self.nograph.borrow_mut();
                let qs = pool
                    .q4k_batch_qs
                    .entry((k, chunk_rows_max))
                    .or_insert_with(|| {
                        Arc::new(
                            api::zeros::<u32>(&[chunk_rows_max * k / 4])
                                .sync_on(stream)
                                .expect("gemm_any_d2d_batch: q4k batch qs alloc"),
                        )
                    })
                    .clone();
                let ds = pool
                    .q4k_batch_ds
                    .entry((k, chunk_rows_max))
                    .or_insert_with(|| {
                        Arc::new(
                            api::zeros::<u32>(&[chunk_rows_max * k.div_ceil(32)])
                                .sync_on(stream)
                                .expect("gemm_any_d2d_batch: q4k batch ds alloc"),
                        )
                    })
                    .clone();
                (qs, ds)
            };
            let mut row_start = 0;
            while row_start < m {
                let rows = (m - row_start).min(16);
                // TEMPURA_Q4K_BATCH_KERNEL selects the batch kernel for the
                // no-graph path (measurement/routing switch, 2026-11-17):
                //   unset/"kpar" -> kpar8 batch (bit-identical per row; default)
                //   "rp"         -> rows-parallel kpar8 batch, grid (m, n)
                //                   (bit-identical per row; measured WASH at
                //                   small m -- see the 2026-11-27 status entry)
                //   "mma"        -> mma.sync tensor-core kernel (sum-order-only
                //                   divergence, probe-gated at 1e-5)
                //   "streamk"    -> stream-K persistent kernel (same gate)
                // The mma/streamk variants are NOT bit-identical to the m=1
                // per-row kpar GEMV: routing them here without ALSO routing
                // m=1 breaks batch-composition invariance (the 6-client A/B
                // byte-identity gate). Measurement-only until that decision.
                let sel = std::env::var("TEMPURA_Q4K_BATCH_KERNEL").unwrap_or_default();
                // Rows-parallel kpar8 batch (grid (m, n)): bit-identical per
                // row to the m-loop kpar8 batch, rows spread across CTAs.
                // MEASURED WASH at m=4 (2026-11-27, the EAGLE verify profile):
                // gate/up 94.7 us vs the m-loop's 85 (the m sibling CTAs'
                // weight re-reads do NOT L2-share), k/v 7.7 vs 9.6, q/o wash
                // -- the m-loop kernel is per-thread COMPUTE-bound (m rows
                // cost ~m x in any per-row-bit-identical organization), so
                // parallelizing the rows only multiplies the weight traffic.
                // Opt-in measurement switch, like the ffma/h2 epilogue
                // washes; the m-loop kpar8 batch stays the default.
                let use_rp = sel == "rp";
                let res = if use_rp {
                    oxide.forward_sm120_kpar_batch_rp_d2d_rows(
                        &act, row_start, &dw.tensor, &out, row_start, rows, n, dw.k_blocks,
                        &x_qs, &x_ds,
                    )
                } else if sel == "mma" {
                    oxide.forward_mma_batch_d2d_rows(
                        &act, row_start, &dw.tensor, &out, row_start, rows, n, dw.k_blocks,
                        &x_qs, &x_ds,
                    )
                } else if sel == "streamk" {
                    oxide.forward_streamk_batch_d2d_rows(
                        &act, row_start, &dw.tensor, &out, row_start, rows, n, dw.k_blocks,
                        &x_qs, &x_ds,
                    )
                } else {
                    oxide.forward_sm120_kpar_batch_d2d_rows(
                        &act, row_start, &dw.tensor, &out, row_start, rows, n, dw.k_blocks,
                        &x_qs, &x_ds,
                    )
                };
                res.unwrap_or_else(|e| {
                    panic!("gemm_any_d2d_batch: Q4K batch GEMM {weight_name}: {e}")
                });
                row_start += rows;
            }
            return out;
        }

        // Q6K batch db: the same recipe for the Q6K projections (v/down_proj
        // and a quantized lm_head in Q4_K_M -- the remaining per-row GEMVs:
        // ~1.65 GB/layer-set + 431 MB lm_head per STEP x m). The kernel is
        // the kpar8_db warp structure (the per-row variant this path
        // dispatches by default) with an m-loop, so every output row is
        // BIT-IDENTICAL to running the per-row GEMV on that row alone
        // (bench-probe-q6k-batch: bit-exact on random data at m in
        // {1,2,4,6} across the v/down/lm_head shapes): composition-invariant
        // at any m. m == 1 keeps the direct per-row kpar GEMV (verified
        // bit-identical at m=1 by the probe -- m-dependent DISPATCH, no
        // m-dependent NUMERICS). TEMPURA_NO_SM120_Q6K_BATCH=1 bisects back
        // to the per-row GEMVs.
        let use_q6k_db_batch = is_q6k
            && m >= 2
            && std::env::var("TEMPURA_NO_SM120_Q6K_BATCH").as_deref() != Ok("1")
            && self
                .oxide_q6k_gemv
                .as_ref()
                .map(|o| o.has_sm120_db_batch())
                .unwrap_or(false);
        if use_q6k_db_batch {
            let dw = self.device_weights_q6k.get(weight_name).unwrap();
            let k = dw.k_blocks * tempura_kernels::cutile_quantized_gemm::Q6K_QK;
            // Compact row-major [m, k] activation (the db batch kernel reads
            // flat f32 rows; the Q8_1 quantize step the Q4K arm needs does
            // not apply here). Shared with the Q4K arm's pool: keyed by
            // (slot, k, m), and a given slot+model has one k per weight.
            let act: Arc<Tensor<f32>> = if a.size() == m * k {
                a.clone()
            } else {
                let compact = {
                    let mut pool = self.nograph.borrow_mut();
                    pool.q4k_batch_act
                        .entry((slot, k, m))
                        .or_insert_with(|| {
                            Arc::new(
                                api::zeros::<f32>(&[m * k])
                                    .sync_on(stream)
                                    .expect("gemm_any_d2d_batch: q6k batch act alloc"),
                            )
                        })
                        .clone()
                };
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            compact.device_pointer().cu_deviceptr() + (r * k * 4) as u64,
                            a.device_pointer().cu_deviceptr() + (r * row_stride * 4) as u64,
                            k,
                            stream,
                        )
                        .expect("gemm_any_d2d_batch: q6k batch act compact D->D");
                    }
                }
                compact
            };
            // Output [m, n]: same cached buffer the per-row path uses. Safe
            // to reuse -- the kernel fully overwrites rows [0, m) x [0, n)
            // (one block per output neuron, direct st.global writes).
            let out: Arc<Tensor<f32>> = {
                let mut pool = self.nograph.borrow_mut();
                match pool.gemm_out.get(&(slot, n, m)) {
                    Some(buf) => buf.clone(),
                    None => {
                        let buf = Arc::new(
                            api::zeros::<f32>(&[m * n])
                                .sync_on(stream)
                                .expect("gemm_any_d2d_batch: output alloc"),
                        );
                        pool.gemm_out.insert((slot, n, m), buf.clone());
                        buf
                    }
                }
            };
            let oxide = self.oxide_q6k_gemv.as_ref().unwrap();
            let mut row_start = 0;
            while row_start < m {
                let rows = (m - row_start).min(16);
                oxide
                    .forward_sm120_db_batch_d2d_rows(
                        &act,
                        row_start,
                        &dw.tensor,
                        &out,
                        row_start,
                        rows,
                        n,
                        dw.k_blocks,
                        stream.cu_stream(),
                    )
                    .unwrap_or_else(|e| {
                        panic!("gemm_any_d2d_batch: Q6K db batch GEMM {weight_name}: {e}")
                    });
                row_start += rows;
            }
            return out;
        }

        // Fallback: M sequential GEMVs (no L2 reuse but still GPU-resident).
        // Output buffer cached by (slot, n, m) and the activation row by
        // (slot, row_stride): the fresh `api::zeros(...).sync_on(...)` this
        // replaces is a FULL cuStreamSynchronize + alloc per call, which at
        // 7 projections x 32 layers x (1 + m) calls serialized the whole
        // step (~1500 drains at m=6).  Buffer reuse is safe: every element
        // of both buffers is overwritten (D->D copy) before it is read, in
        // stream order, and no projection output outlives its layer.
        let out: Arc<Tensor<f32>> = {
            let mut pool = self.nograph.borrow_mut();
            match pool.gemm_out.get(&(slot, n, m)) {
                Some(buf) => buf.clone(),
                None => {
                    let buf = Arc::new(
                        api::zeros::<f32>(&[m * n])
                            .sync_on(stream)
                            .expect("gemm_any_d2d_batch: output alloc"),
                    );
                    pool.gemm_out.insert((slot, n, m), buf.clone());
                    buf
                }
            }
        };
        let a_row: Arc<Tensor<f32>> = {
            let mut pool = self.nograph.borrow_mut();
            match pool.a_row.get(&(slot, row_stride)) {
                Some(buf) => buf.clone(),
                None => {
                    // Rank 2 ([1, row_stride]): the m=1 slot GEMVs hand
                    // this to cutile_gemv_coalesced, which expects a rank-2
                    // x (the normed-hidden tensors the decode path passes
                    // are [1, h_pad]).
                    let buf = Arc::new(
                        api::zeros::<f32>(&[1, row_stride])
                            .sync_on(stream)
                            .expect("gemm_any_d2d_batch: a_row alloc"),
                    );
                    pool.a_row.insert((slot, row_stride), buf.clone());
                    buf
                }
            }
        };
        for r in 0..m {
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    a_row.device_pointer().cu_deviceptr(),
                    a.device_pointer().cu_deviceptr() + (r * row_stride * 4) as u64,
                    row_stride,
                    stream,
                )
                .expect("gemm_any_d2d_batch: a_row D->D slice");
            }
            let result = self.gemm_any_d2d_slot(&a_row, weight_name, 1, slot);
            // Copy row r out IMMEDIATELY, inside the loop: the m=1 slot
            // GEMVs return the SHARED slot scratch, so deferring the
            // concat past the next row's GEMV hands every row the LAST
            // row's result (found by the p24 streaming A/B: all clients
            // generated one shared sequence -- every projection returned
            // m copies of the final row).
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    out.device_pointer().cu_deviceptr() + (r * n * 4) as u64,
                    result.device_pointer().cu_deviceptr(),
                    n,
                    stream,
                )
                .expect("gemm_any_d2d_batch: concat D->D");
            }
        }
        out
    }

    /// Prefill (m > 1) GEMM via the MXFP4 tensor-core path: on-GPU activation
    /// quantization + `mxf4_batch_gemm_tiled` (stream-K persistent, arbitrary M).
    ///
    /// Engagement guard: `a` must be a compact row-major `[m, k]` activation
    /// (`a.size() == m * dw.k`), e.g. RMSNorm rows when `h_pad == h`. Strided or
    /// padded activations (h_pad > h) are not layout-compatible and fall back.
    ///
    /// The quant kernel never loads rows >= m_valid, so the compact input needs
    /// no staged padding rows; rows `m..m_pad` of the output are zeros and are
    /// trimmed so callers always receive exactly `[m, n]`.
    fn gemm_mxfp4_prefill(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        slot: usize,
    ) -> Option<Arc<Tensor<f32>>> {
        self.gemm_mxfp4_prefill_ep(a, weight_name, m, slot, PrefillEpilogue::None)
    }

    /// Fused-epilogue flavors of the MXFP4 prefill GEMM:
    /// - `Silu`: the UP projection, C = silu(gate) * up (gate = the gate
    ///   projection's output; eliminates the separate silu_mul kernel).
    /// - `AddRes`: the DOWN projection, C = acc + residual (eliminates the
    ///   separate vector_add; requires h_pad == n and m == m_pad so the
    ///   residual's rows and strides match).
    /// Returns None when the fused variant is not eligible -- the caller
    /// falls back to the plain path.
    fn gemm_mxfp4_prefill_ep(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        slot: usize,
        ep: PrefillEpilogue<'_>,
    ) -> Option<Arc<Tensor<f32>>> {
        // TEMPURA_PREFILL_PRECISION=mxfp4 opts the prefill projections
        // back INTO the MXFP4 fast path (default since 2026-11-21: exact).
        // of the MXFP4 tensor-core GEMM. The E2M1 activation quantization
        // (+ the Q6K->MXFP4 double-quantized down_proj) concentrates a
        // rel~0.1 logit band on single-prefill workloads: MMLU GPU 51.2%
        // vs CPU 61.6% (2026-11-13) while ppl diluted the same error
        // across exact-decode positions. Every dispatch site falls back to
        // the exact paths (Q6K sm120 batch GEMV preserves Q6K precision;
        // Q4K routes through the bit-identical kpar8 batch GEMM, then
        // host-dequant f32 GEMM).
        if prefill_precision_exact() {
            return None;
        }
        let mxfp4 = self.mxfp4_gemm.as_ref()?;
        let dw = self.device_weights_mxfp4_tiled.get(weight_name)?;
        let k = dw.k;
        if k % 64 != 0 {
            return None;
        }
        let n = dw.n;
        let m_pad = m.div_ceil(16) * 16;
        // Fused-epilogue eligibility: check BEFORE quantizing so the caller
        // can fall back wholesale (plain GEMM + separate silu/add kernels).
        match &ep {
            PrefillEpilogue::None => {}
            PrefillEpilogue::Silu(gate) => {
                // MEASURED REGRESSION (2026-10-29, bench-real-model: prefill
                // 7257 -> 6994 tok/s): the epilogue reads gate/res at the
                // m16n8 accumulator's scattered store addresses (~32B
                // transactions), which costs more than the eliminated
                // silu_mul / vector_add kernels. Default OFF; opt in with
                // TEMPURA_FUSED_EPILOGUE=1 to re-experiment (e.g. after
                // staging the epilogue read through smem coalesced).
                if !std::env::var("TEMPURA_FUSED_EPILOGUE")
                    .map(|v| v == "1")
                    .unwrap_or(false)
                {
                    return None;
                }
                if !mxfp4.silu_eligible(m_pad as u32, n as u32) || gate.size() != m_pad * n {
                    return None;
                }
            }
            PrefillEpilogue::AddRes(res) => {
                if !std::env::var("TEMPURA_FUSED_EPILOGUE")
                    .map(|v| v == "1")
                    .unwrap_or(false)
                {
                    return None;
                }
                if !mxfp4.add_eligible(m_pad as u32, n as u32) || m_pad != m || res.size() != m * n
                {
                    return None;
                }
            }
        }
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();

        // The activation may be row-strided wider than k (h != h_pad models:
        // Qwen2.5's rmsnorm emits h_pad=4096-strided rows against native
        // k=3584 weights -- without this the old a.size() == m*k guard
        // rejected every Qwen prefill GEMM to the 8 tok/s host-dequant
        // fallback). Infer the stride from the flat size and D->D-compact
        // the valid rows to contiguous k, which is what the quant kernel +
        // GEMM consume.
        let stride = if a.size() == m * k {
            k
        } else if a.size() % m == 0 {
            let s = a.size() / m;
            if s >= k && s % 32 == 0 {
                s
            } else {
                return None;
            }
        } else {
            return None;
        };
        let a_eff: Arc<Tensor<f32>> = if stride == k {
            a.clone()
        } else {
            let compact: Arc<Tensor<f32>> = {
                let mut bufs = self.mxfp4_compact_scratch.borrow_mut();
                match bufs.get(&(m_pad, k)) {
                    Some(buf) => buf.clone(),
                    None => {
                        // m_pad rows: the quant kernel reads m_pad rows
                        // (m_valid-masked scales), matching the unstrided
                        // path's tolerance of pad-row garbage.
                        let buf = Arc::new(
                            api::zeros::<f32>(&[m_pad * k])
                                .sync_on(stream)
                                .expect("mxfp4 compact buffer alloc failed"),
                        );
                        bufs.insert((m_pad, k), buf.clone());
                        buf
                    }
                }
            };
            let src_base = a.device_pointer().cu_deviceptr();
            let dst_base = compact.device_pointer().cu_deviceptr();
            for r in 0..m {
                let src = src_base + (r * stride * std::mem::size_of::<f32>()) as u64;
                let dst = dst_base + (r * k * std::mem::size_of::<f32>()) as u64;
                unsafe {
                    cuda_core::memcpy_dtod_async::<f32>(dst, src, k, stream)
                        .expect("mxfp4 compact D->D copy failed");
                }
            }
            compact
        };

        // Grow-on-demand activation buffers. Reused across layers and chunks at
        // whatever [m_pad, k] stride the current call uses (each call's quant +
        // GEMM agree on the stride; no state crosses calls). The alloc's
        // stream sync guarantees prior consumers have finished before the old
        // buffer is dropped.
        let packed_sz = m_pad * k / 2;
        let scales_sz = (m_pad / 16) * (k / 32);
        {
            let mut buf = self.prefill_mxfp4_packed.borrow_mut();
            if buf.as_ref().is_none_or(|t| t.size() < packed_sz) {
                *buf = Some(Arc::new(
                    api::zeros::<u8>(&[packed_sz])
                        .sync_on(stream)
                        .expect("prefill mxfp4 packed buffer alloc"),
                ));
            }
        }
        {
            let mut buf = self.prefill_mxfp4_scales.borrow_mut();
            if buf.as_ref().is_none_or(|t| t.size() < scales_sz) {
                *buf = Some(Arc::new(
                    api::zeros::<u8>(&[scales_sz])
                        .sync_on(stream)
                        .expect("prefill mxfp4 scales buffer alloc"),
                ));
            }
        }
        let packed = self.prefill_mxfp4_packed.borrow().as_ref().unwrap().clone();
        let scales = self.prefill_mxfp4_scales.borrow().as_ref().unwrap().clone();
        mxfp4
            .quantize_activation(
                &a_eff,
                &packed,
                &scales,
                m_pad as u32,
                k as u32,
                m as u32,
                cu_stream,
            )
            .unwrap_or_else(|e| panic!("mxfp4 prefill quant {weight_name}: {e}"));
        if self.debug_nan_trace {
            let ab: Vec<f32> = Arc::clone(&a_eff).to_host_vec().sync_on(stream).expect("dbg a");
            let pb: Vec<u8> = Arc::clone(&packed)
                .to_host_vec()
                .sync_on(stream)
                .expect("dbg packed");
            let sb: Vec<u8> = Arc::clone(&scales)
                .to_host_vec()
                .sync_on(stream)
                .expect("dbg scales");
            let asum: u64 = ab.iter().map(|v| v.to_bits() as u64).sum();
            let fresh_p = m_pad * k / 2;
            let fresh_s = (m_pad / 16) * (k / 32);
            let psum: u64 = pb.iter().map(|&b| b as u64).sum();
            let pfr: u64 = pb[..fresh_p.min(pb.len())].iter().map(|&b| b as u64).sum();
            let ssum: u64 = sb.iter().map(|&b| b as u64).sum();
            let sfr: u64 = sb[..fresh_s.min(sb.len())].iter().map(|&b| b as u64).sum();
            eprintln!(
                "[nan-trace] {weight_name} quant: a_sum={asum} packed_fresh={pfr} (len={} fresh={fresh_p}) \
                 scales_fresh={sfr} (len={} fresh={fresh_s} full={ssum}) (m={m} k={k})",
                pb.len(),
                sb.len()
            );
        }

        // Output: [m_pad, n] from the per-slot pool. Every element is written
        // by the GEMM, so a grown-then-reused buffer needs no re-zeroing.
        let out = {
            let mut pool = self.prefill_scratch.borrow_mut();
            if pool[slot].as_ref().is_none_or(|t| t.size() < m_pad * n) {
                pool[slot] = Some(Arc::new(
                    api::zeros::<f32>(&[m_pad * n])
                        .sync_on(stream)
                        .expect("prefill output buffer alloc"),
                ));
            }
            pool[slot].as_ref().unwrap().clone()
        };
        // Single launch at full m_pad. (An earlier revision chunked this at
        // m=16 rows believing the cutlass-mlir backend miscompiled larger
        // grids; the real bug was our own accumulator store mapping writing
        // up to 7 rows past every m16 tile into the cudaMallocAsync pool --
        // silent corruption at small grids, illegal access at large ones.
        // Fixed and validated against a random-data CPU reference at every
        // shape up to (128, 4096, 4096) in tools/mxf4-gemv.)
        match &ep {
            PrefillEpilogue::None => {
                mxfp4
                    .forward(
                        &packed,
                        &scales,
                        &dw.packed,
                        &dw.tiled_scales,
                        &out,
                        m_pad as u32,
                        n as u32,
                        (k / 64) as u32,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 prefill gemm {weight_name}: {e}"));
            }
            PrefillEpilogue::Silu(gate) => {
                mxfp4
                    .forward_silu(
                        &packed,
                        &scales,
                        &dw.packed,
                        &dw.tiled_scales,
                        gate,
                        &out,
                        m_pad as u32,
                        n as u32,
                        (k / 64) as u32,
                    )
                    .expect("mxfp4 prefill gemm+silu eligibility checked above")
                    .unwrap_or_else(|e| panic!("mxfp4 prefill gemm+silu {weight_name}: {e}"));
            }
            PrefillEpilogue::AddRes(res) => {
                mxfp4
                    .forward_add(
                        &packed,
                        &scales,
                        &dw.packed,
                        &dw.tiled_scales,
                        res,
                        &out,
                        m_pad as u32,
                        n as u32,
                        (k / 64) as u32,
                    )
                    .expect("mxfp4 prefill gemm+add eligibility checked above")
                    .unwrap_or_else(|e| panic!("mxfp4 prefill gemm+add {weight_name}: {e}"));
            }
        }
        if self.debug_nan_trace {
            let ob: Vec<f32> = Arc::clone(&out)
                .to_host_vec()
                .sync_on(stream)
                .expect("dbg out");
            let osum: u64 = ob[..(m_pad * n).min(ob.len())]
                .iter()
                .map(|v| v.to_bits() as u64)
                .sum();
            // Per-row zero census: localizes which m_pad rows the GEMM left
            // unwritten or zeroed (prefill m < m_pad bisection).
            let zero_rows: Vec<usize> = (0..m_pad)
                .filter(|&r| ob[r * n..(r + 1) * n].iter().all(|v| v.to_bits() == 0))
                .collect();
            let nan_rows = ob
                .chunks(n)
                .filter(|c| c.iter().any(|v| v.is_nan()))
                .count();
            eprintln!(
                "[nan-trace] {weight_name} mxfp4-gemm (16-row chunks): out_fresh={osum} \
                 (len={} m_pad*n={}) zero_rows={}/{} first_zero={:?} nan_rows={nan_rows}",
                ob.len(),
                m_pad * n,
                zero_rows.len(),
                m_pad,
                zero_rows.first(),
            );
        }

        if m_pad == m {
            Some(out)
        } else {
            // Trim [m_pad, n] -> [m, n]: fresh tensor + one D->D row copy so
            // downstream consumers see the exact shape the fallback path
            // returns (they all index rows by the explicit seq_len/m param,
            // but shape-exactness keeps every assert and size check honest).
            let trimmed = Arc::new(
                api::zeros::<f32>(&[m * n])
                    .sync_on(stream)
                    .expect("prefill trim alloc"),
            );
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    trimmed.device_pointer().cu_deviceptr(),
                    out.device_pointer().cu_deviceptr(),
                    m * n,
                    stream,
                )
                .expect("prefill mxfp4 trim copy");
            }
            Some(trimmed)
        }
    }

    /// Prefill (m > 1) Q6_K GEMM for TEMPURA_PREFILL_PRECISION=exact: the
    /// LARGE-m INT8 tensor-core kernel (`q6k_mma128_batch_sm120`), up to 128
    /// rows per launch with the weight matrix read ONCE per launch (2026-
    /// 11-17d: the 16-row sm120 batch chunks re-read the weights m/16 times
    /// at ~95 GB/s and dominated the exact-mode prefill cost). Q8_1
    /// activations -- llama.cpp's Q6_K x Q8_K class, the same activation
    /// treatment the exact-mode Q4K side already uses; NOT bit-identical to
    /// the f32-activation sm120 batch route (quality gated by bench-mmlu /
    /// ppl; layout gated by bench-probe-q6k-batch's mma128 arm).
    /// TEMPURA_Q6K_PREFILL_KERNEL=sm120 restores the f32-activation route;
    /// =mma128 bisects back to the exact-int kernel (since 2026-11-20 the
    /// route defaults to the mmq-structured `q6k_mmq_batch_sm120` when
    /// available -- f16 (d*sc) pre-extraction, the q4k mmq class).
    /// Returns None when the kernel is unavailable or the activation is not
    /// a compact `[m, k]` layout.
    fn gemm_q6k_prefill_mma128(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        slot: usize,
    ) -> Option<Arc<Tensor<f32>>> {
        if m < 2 {
            return None;
        }
        let oxide6 = self.oxide_q6k_gemv.as_ref()?;
        if !oxide6.has_mma128_batch() {
            return None;
        }
        // The Q8_1 quantize kernel lives in the q4k oxide module.
        let oxide4 = self.oxide_q4k_gemv.as_ref()?;
        let dw = self.device_weights_q6k.get(weight_name)?;
        let k = dw.k_blocks * 256;
        if a.size() != m * k {
            return None;
        }
        let n = dw.n;
        let stream = self.matmul.stream();
        let out = {
            let mut pool = self.prefill_scratch.borrow_mut();
            if pool[slot].as_ref().is_none_or(|t| t.size() < m * n) {
                pool[slot] = Some(Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(stream)
                        .expect("q6k mma128 prefill output buffer alloc"),
                ));
            }
            pool[slot].as_ref().unwrap().clone()
        };
        // Q8_1 scratch for one 128-row chunk (shared with the q4k route's
        // pool -- same format, keyed (k, rows)).
        let chunk_rows_max = m.min(128);
        let (x_qs, x_ds) = {
            let mut pool = self.nograph.borrow_mut();
            let qs = pool
                .q4k_batch_qs
                .entry((k, chunk_rows_max))
                .or_insert_with(|| {
                    Arc::new(
                        api::zeros::<u32>(&[chunk_rows_max * k / 4])
                            .sync_on(stream)
                            .expect("gemm_q6k_prefill_mma128: qs alloc"),
                    )
                })
                .clone();
            let ds = pool
                .q4k_batch_ds
                .entry((k, chunk_rows_max))
                .or_insert_with(|| {
                    Arc::new(
                        api::zeros::<u32>(&[chunk_rows_max * k.div_ceil(32)])
                            .sync_on(stream)
                            .expect("gemm_q6k_prefill_mma128: ds alloc"),
                    )
                })
                .clone();
            (qs, ds)
        };
        let mut row = 0usize;
        while row < m {
            let rows = (m - row).min(128);
            oxide4
                .quantize_q8_1_window(a, row, &x_qs, &x_ds, rows, k)
                .unwrap_or_else(|e| {
                    panic!("q6k mma128 prefill quantize {weight_name} rows {row}..{}: {e}", row + rows)
                });
            // 2026-11-20: the mmq-structured kernel (cp.async smem staging,
            // f16 (d*sc) pre-extraction -- the q4k mmq class ported to Q6K)
            // is the DEFAULT for the exact route; TEMPURA_Q6K_PREFILL_KERNEL
            // =mma128 bisects back to the exact-int f32-scale kernel.
            let use_mmq = oxide6.has_mmq_batch()
                && n % 128 == 0
                && std::env::var("TEMPURA_Q6K_PREFILL_KERNEL").as_deref() != Ok("mma128");
            if use_mmq {
                // 2026-11-21 q6k k-split (the q4k pattern ported): down_proj
                // n=4096 runs (4096/128)*4 = 128 CTAs on 170 SMs = 75% fill
                // (the fishtank sweep measured the shape 0.206 -> 0.158 ms
                // at S=5). Rule: slots < 256 -> S = round(640/slots), clamp
                // [1, 8]; slots >= 256 stays UNSPLIT -- unlike the q4k side,
                // the q6k large-n shape is lm_head (n=128256, k_blocks=16)
                // where the partials traffic (S * 128 * 128256 * 4 B)
                // dominates any fill gain. S depends ONLY on n (composition
                // invariance; the 128-row chunk is fixed).
                // TEMPURA_Q6K_MMQ_SPLIT=0 bisects off (S=1 everywhere).
                let slots = (n / 128) * 4;
                let want_split = oxide6.has_mmq_split_batch()
                    && std::env::var("TEMPURA_Q6K_MMQ_SPLIT")
                        .map(|v| v != "0")
                        .unwrap_or(true);
                let splits = if want_split && slots < 256 {
                    let target = (640f64 / slots as f64).round() as usize;
                    target.clamp(1, 8).min(dw.k_blocks)
                } else {
                    1
                };
                // 2026-11-22: the q4k J treatment ported (wide token tiles
                // + padded smem strides). J is numerics-neutral and n-only.
                // TEMPURA_Q6K_MMQ_J=32|64|128 bisects.
                let j6 = std::env::var("TEMPURA_Q6K_MMQ_J")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|v| matches!(v, 32 | 64 | 128))
                    .unwrap_or(64);
                let launch = |rows: usize| {
                    if splits > 1 {
                        let partials = {
                            let mut pool = self.nograph.borrow_mut();
                            pool.q6k_mmq_partials
                                .entry((splits, chunk_rows_max, n))
                                .or_insert_with(|| {
                                    Arc::new(
                                        api::zeros::<f32>(&[splits * chunk_rows_max * n])
                                            .sync_on(stream)
                                            .expect("gemm_q6k_prefill_mma128: mmq partials alloc"),
                                    )
                                })
                                .clone()
                        };
                        oxide6.forward_mmq_split_batch_d2d_rows(
                            a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &x_qs, &x_ds,
                            splits, &partials, j6,
                        )
                    } else {
                        oxide6.forward_mmq_batch_d2d_rows(
                            a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &x_qs, &x_ds,
                            j6,
                        )
                    }
                };
                launch(rows).unwrap_or_else(|e| {
                    panic!(
                        "q6k mmq prefill batch {weight_name} rows {row}..{}: {e}",
                        row + rows
                    )
                });
            } else {
                oxide6
                    .forward_mma128_batch_d2d_rows(
                        a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &x_qs, &x_ds,
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "q6k mma128 prefill batch {weight_name} rows {row}..{}: {e}",
                            row + rows
                        )
                    });
            }
            row += rows;
        }
        Some(out)
    }

    /// Prefill (m > 1) Q6_K GEMM via the sm120 M-row batch GEMV, chunked over
    /// rows: one launch per <= 16 rows, each reading the packed weights once
    /// into shared memory and writing its rows of the `[m, n]` output.
    fn gemm_q6k_prefill_batch(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        slot: usize,
    ) -> Option<Arc<Tensor<f32>>> {
        if m < 2 {
            return None;
        }
        // TEMPURA_PREFILL_PRECISION=exact: the tensor-core mma128 route
        // (weights once per launch; Q8_1 activations). TEMPURA_Q6K_PREFILL_
        // KERNEL=sm120 bisects back to the f32-activation batch GEMV.
        if prefill_precision_exact()
            && std::env::var("TEMPURA_Q6K_PREFILL_KERNEL").as_deref() != Ok("sm120")
        {
            if let Some(out) = self.gemm_q6k_prefill_mma128(a, weight_name, m, slot) {
                return Some(out);
            }
        }
        let oxide = self.oxide_q6k_gemv.as_ref()?;
        if !oxide.has_sm120_batch() {
            return None;
        }
        let dw = self.device_weights_q6k.get(weight_name)?;
        let k = dw.k_blocks * 256;
        if a.size() != m * k {
            return None;
        }
        let n = dw.n;
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();
        let out = {
            let mut pool = self.prefill_scratch.borrow_mut();
            if pool[slot].as_ref().is_none_or(|t| t.size() < m * n) {
                pool[slot] = Some(Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(stream)
                        .expect("q6k prefill output buffer alloc"),
                ));
            }
            pool[slot].as_ref().unwrap().clone()
        };
        // Chunks of 2..=16 rows: the kernel's shared-memory reduction area caps
        // one launch at 16 rows and it rejects m < 2.
        let mut row = 0usize;
        for &rows in &crate::pipeline::capped_batch_chunks(m, 2, 16) {
            oxide
                .forward_sm120_batch_rows(
                    a,
                    row,
                    &dw.tensor,
                    &out,
                    row,
                    n,
                    dw.k_blocks,
                    rows,
                    cu_stream,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "q6k prefill batch {weight_name} rows {row}..{}: {e}",
                        row + rows
                    )
                });
            row += rows;
        }
        Some(out)
    }

    /// Prefill (m > 1) Q4K GEMM for TEMPURA_PREFILL_PRECISION=exact.
    /// Quality route: no MXFP4 E2M1 activation quantization, no
    /// double-quantization -- Q4K weights x Q8_1 activations, the same
    /// numerical class as the decode kpar8 GEMV.
    ///
    /// Kernel selection (TEMPURA_Q4K_PREFILL_KERNEL=kpar8|mma|wide|mmq|streamk,
    /// default mma = the measured fastest reference-class variant,
    /// 2026-11-17d probe-prefill-tc: mma ~3.9-4.5x kpar8_batch at prefill
    /// shapes, 350-446 GB/s vs 70-128 GB/s effective weight read):
    /// - mma (default): INT8 tensor cores. m <= 16 routes through
    ///   `q4k_mma_batch_sm120`; m > 16 through `q4k_mma128_batch_sm120`
    ///   (8 m16 tiles per launch, weight matrix read ONCE per launch --
    ///   2026-11-17d: the 16-row chunking re-read weights m/16 times,
    ///   which dominated the exact-mode prefill cost). Per-row numerics
    ///   of BOTH are bitwise-equal to each other (same fragment mapping
    ///   and accumulation order) and NOT bit-identical to the per-row
    ///   kpar8 GEMV -- the only divergence is the f32 accumulation order
    ///   (probe-gated <= 1e-5 rel, measured 2.8e-9..7.5e-8). Per-row
    ///   numerics are independent of the row window (rows predicated on
    ///   d_row < m), so chunking is batch-composition-invariant.
    /// - kpar8: `q4k_gemv_sm120_kpar8_batch`, bit-identical per row to the
    ///   decode GEMV (the original 2026-11-17c route, bisect switch).
    /// - wide: `q4k_mma128w_batch_sm120`, 64 neurons/block (opt-in; measured
    ///   a wash vs mma128 -- see the 2026-11-18 status entry).
    /// - streamk: persistent-block variant (wins only at small n).
    ///
    /// Returns None when the weight is not Q4K, the kernel is unavailable,
    /// or the activation is not a compact `[m, k]` layout (the caller falls
    /// back to host-dequant f32 GEMM).
    fn gemm_q4k_prefill_batch(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        slot: usize,
    ) -> Option<Arc<Tensor<f32>>> {
        if m < 2 {
            return None;
        }
        let oxide = self.oxide_q4k_gemv.as_ref()?;
        if !oxide.uses_raw_gguf {
            return None;
        }
        #[derive(Clone, Copy, PartialEq)]
        enum PrefillQ4kKernel {
            Kpar8,
            Mma16,
            Mma128,
            Mma128w,
            Mmq,
            Streamk,
        }
        let sel = std::env::var("TEMPURA_Q4K_PREFILL_KERNEL").unwrap_or_default();
        let n = self.device_weights_q4k.get(weight_name)?.n;
        // Wide variant (TEMPURA_Q4K_PREFILL_KERNEL=wide, opt-in): 64
        // neurons/block, warp-owned. MEASURED 2026-11-18: a WASH vs mma128
        // at every shape (best grid_y swept 1/2/4/8: gate/up 0.287 vs
        // 0.293 ms, q/o equal, k_proj worse) -- the kernel is bound by the
        // per-mma f32 scale chain + A-fragment load structure, NOT by the
        // activation L2 re-reading the wide layout removes (the hypothesis
        // from the llama.cpp mmq I=128-neuron tiling). Kept as a documented,
        // probe-gated variant for follow-up work. Sum-order-only divergence
        // from mma128 (sequential (kb,mw) accumulation -- NOT bitwise vs
        // mma16, <= 1e-5 vs kpar8).
        let mma128w_ok = m > 16
            && n % 64 == 0
            && oxide.has_mma128w_batch()
            && sel == "wide";
        let mma128_ok = m > 16 && oxide.has_mma128_batch();
        // MMQ-structured variant (TEMPURA_Q4K_PREFILL_KERNEL=mmq): 128
        // neurons x 32 tokens per CTA, smem-staged operands, f16 scale
        // pre-extraction (llama.cpp mmq class). NOT bit-identical to
        // mma128 -- gated by the mmq probe arm (CPU mirror) + MMLU/ppl.
        let mmq_ok = m > 16 && n % 128 == 0 && oxide.has_mmq_batch();
        // Default: the mmq variant (measured 4073 tok/s pp128 exact vs
        // mma128's 2732 -- 2026-11-19; probe-gated by bench-probe-q4k-batch's
        // mmq arm + MMLU/ppl at the f16-scale class). NOT bit-identical to
        // the per-row kpar8 GEMV (f16 (d*sc)/(dmin*mv) roundings) -- the
        // exact route keeps its documented class band, gated end-to-end.
        let variant = match sel.as_str() {
            "kpar8" => PrefillQ4kKernel::Kpar8,
            "mma128" if mma128_ok => PrefillQ4kKernel::Mma128,
            "mmq" if mmq_ok => PrefillQ4kKernel::Mmq,
            "wide" if mma128w_ok => PrefillQ4kKernel::Mma128w,
            "streamk" if oxide.has_streamk_batch() => PrefillQ4kKernel::Streamk,
            // default: the measured fastest reference-class variant
            _ if mmq_ok => PrefillQ4kKernel::Mmq,
            _ if mma128w_ok => PrefillQ4kKernel::Mma128w,
            _ if mma128_ok => PrefillQ4kKernel::Mma128,
            _ if oxide.has_mma_batch() => PrefillQ4kKernel::Mma16,
            _ if oxide.has_sm120_kpar_batch() => PrefillQ4kKernel::Kpar8,
            _ => return None,
        };
        if variant == PrefillQ4kKernel::Kpar8 && !oxide.has_sm120_kpar_batch() {
            return None;
        }
        let dw = self.device_weights_q4k.get(weight_name)?;
        let k = dw.k_blocks * Q4K_BLOCK_SIZE;
        if a.size() != m * k {
            return None;
        }
        let n = dw.n;
        let stream = self.matmul.stream();
        let out = {
            let mut pool = self.prefill_scratch.borrow_mut();
            if pool[slot].as_ref().is_none_or(|t| t.size() < m * n) {
                pool[slot] = Some(Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(stream)
                        .expect("q4k prefill output buffer alloc"),
                ));
            }
            pool[slot].as_ref().unwrap().clone()
        };
        // Q8_1 scratch for one chunk (the quantize step inside the batch
        // wrappers writes exactly rows * k elements; k is a multiple of 256
        // so per-32-element blocks never cross rows). The mma128 route
        // chunks at 128 rows; the others at 16.
        let chunk_rows = if variant == PrefillQ4kKernel::Mma128
            || variant == PrefillQ4kKernel::Mma128w
            || variant == PrefillQ4kKernel::Mmq
        {
            128
        } else {
            16
        };
        let chunk_rows_max = m.min(chunk_rows);
        let (x_qs, x_ds) = {
            let mut pool = self.nograph.borrow_mut();
            let qs = pool
                .q4k_batch_qs
                .entry((k, chunk_rows_max))
                .or_insert_with(|| {
                    Arc::new(
                        api::zeros::<u32>(&[chunk_rows_max * k / 4])
                            .sync_on(stream)
                            .expect("gemm_q4k_prefill_batch: qs alloc"),
                    )
                })
                .clone();
            let ds = pool
                .q4k_batch_ds
                .entry((k, chunk_rows_max))
                .or_insert_with(|| {
                    Arc::new(
                        api::zeros::<u32>(&[chunk_rows_max * k.div_ceil(32)])
                            .sync_on(stream)
                            .expect("gemm_q4k_prefill_batch: ds alloc"),
                    )
                })
                .clone();
            (qs, ds)
        };
        let mut row = 0usize;
        while row < m {
            let rows = (m - row).min(chunk_rows);
            let res = match variant {
                PrefillQ4kKernel::Kpar8 => oxide.forward_sm120_kpar_batch_d2d_rows(
                    a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &x_qs, &x_ds,
                ),
                PrefillQ4kKernel::Mma16 => oxide.forward_mma_batch_d2d_rows(
                    a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &x_qs, &x_ds,
                ),
                PrefillQ4kKernel::Mma128 => oxide.forward_mma128_batch_d2d_rows(
                    a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &x_qs, &x_ds,
                ),
                PrefillQ4kKernel::Mma128w => oxide.forward_mma128w_batch_d2d_rows(
                    a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &x_qs, &x_ds,
                ),
                PrefillQ4kKernel::Mmq => {
                    // 2026-11-22 differential round: J = tokens per CTA.
                    // The nsys differential vs llama.cpp (same GPU, same
                    // model) showed our J=32 kernel 2.3x slower per shape
                    // than their mul_mat_q on gate/up -- their config at
                    // pp128 stages the weights ONCE per 128-token tile
                    // (J=128) while J=32 re-stages them 4x (grid.y=4).
                    // J is numerics-neutral (per-element accumulation
                    // order is J-independent) and chosen by n ONLY
                    // (composition invariance). (J, S) calibrated on the
                    // fishtank J x S sweep after the 2026-11-22 smem
                    // stride-padding bank-conflict fix (ncu: 6-way
                    // conflicts on the fragment loads, 78% of wavefronts):
                    // n=1024 -> J=64 S=8 (0.014 ms), n=4096 -> J=64 S=5
                    // (0.031), n=14336 -> J=64 S=5 / J=128 S=3 (0.091
                    // both; J=64 picked for the 2-CTA/SM co-residency).
                    // TEMPURA_Q4K_MMQ_J=32|64|128 overrides J (bisect);
                    // TEMPURA_Q4K_MMQ_SPLIT=0 bisects S to 1.
                    let (mut j, mut splits) = if n <= 1024 {
                        (64, 8)
                    } else if n <= 4096 {
                        (64, 5)
                    } else {
                        (64, 5)
                    };
                    if let Ok(v) = std::env::var("TEMPURA_Q4K_MMQ_J") {
                        if let Ok(p) = v.parse::<usize>() {
                            if matches!(p, 32 | 64 | 128) {
                                j = p;
                            }
                        }
                    }
                    let want_split = oxide.has_mmq_split_batch()
                        && std::env::var("TEMPURA_Q4K_MMQ_SPLIT")
                            .map(|v| v != "0")
                            .unwrap_or(true);
                    if !want_split {
                        splits = 1;
                    }
                    splits = splits.min(dw.k_blocks);
                    // 2026-11-28 shared-quantize groups: q/k/v and gate/up
                    // project the SAME activation, so the Q8_1 quantize is
                    // computed ONCE per (activation ptr, row window, k) and
                    // the sibling GEMMs replay the cached qs/ds through the
                    // _prequant entry points (same kernel, same operands --
                    // byte-identical outputs). Scoped by
                    // `quant_share_active`, set only around the two call
                    // groups in the prefill layer loop. Each key owns
                    // DEDICATED buffers (never the shared pooled x_qs --
                    // see the struct doc for the multi-window aliasing bug
                    // this avoids), reused across groups stream-ordered and
                    // re-quantized when the generation mismatches.
                    let share = self.quant_share_active.get()
                        && std::env::var("TEMPURA_NO_QUANT_SHARE").as_deref() != Ok("1");
                    let (qs_use, ds_use) = if share {
                        let key = (
                            a.device_pointer().cu_deviceptr() as usize,
                            row,
                            k,
                        );
                        let gen = self.quant_share_gen.get();
                        let dbg_qs = std::env::var("TEMPURA_DEBUG_QUANT_SHARE").is_ok();
                        let mut cache = self.quant_share_cache.borrow_mut();
                        let entry = cache
                            .entry(key)
                            .or_insert_with(|| {
                                if dbg_qs {
                                    eprintln!("[qshare] ALLOC key={key:?} rows={rows} k={k}");
                                }
                                QuantShareEntry::new(rows, k, &stream)
                            });
                        if entry.qs.size() < rows * k / 4 || entry.ds.size() < rows * k.div_ceil(32)
                        {
                            if dbg_qs {
                                eprintln!("[qshare] GROW key={key:?} rows={rows}");
                            }
                            entry.grow(rows, k, &stream);
                        }
                        if entry.gen != gen {
                            if dbg_qs {
                                eprintln!("[qshare] MISS key={key:?} gen={gen} rows={rows} {weight_name}");
                            }
                            oxide
                                .quantize_q8_1_window(a, row, &entry.qs, &entry.ds, rows, k)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "q4k prefill quantize {weight_name} rows {row}..{}: {e}",
                                        row + rows
                                    )
                                });
                            entry.gen = gen;
                        }
                        (entry.qs.clone(), entry.ds.clone())
                    } else {
                        oxide
                            .quantize_q8_1_window(a, row, &x_qs, &x_ds, rows, k)
                            .unwrap_or_else(|e| {
                                panic!(
                                    "q4k prefill quantize {weight_name} rows {row}..{}: {e}",
                                    row + rows
                                )
                            });
                        (x_qs.clone(), x_ds.clone())
                    };
                    if splits > 1 {
                        let partials = {
                            let mut pool = self.nograph.borrow_mut();
                            pool.q4k_mmq_partials
                                .entry((splits, chunk_rows_max, n))
                                .or_insert_with(|| {
                                    Arc::new(
                                        api::zeros::<f32>(&[splits * chunk_rows_max * n])
                                            .sync_on(stream)
                                            .expect("gemm_q4k_prefill_batch: mmq partials alloc"),
                                    )
                                })
                                .clone()
                        };
                        oxide.forward_mmq_split_batch_d2d_rows_prequant(
                            a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &qs_use, &ds_use,
                            splits, &partials, j,
                        )
                    } else {
                        oxide.forward_mmq_batch_d2d_rows_prequant(
                            a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &qs_use, &ds_use,
                            j,
                        )
                    }
                }
                PrefillQ4kKernel::Streamk => oxide.forward_streamk_batch_d2d_rows(
                    a, row, &dw.tensor, &out, row, rows, n, dw.k_blocks, &x_qs, &x_ds,
                ),
            };
            res.unwrap_or_else(|e| {
                panic!(
                    "q4k prefill batch {weight_name} rows {row}..{}: {e}",
                    row + rows
                )
            });
            row += rows;
        }
        Some(out)
    }

    /// GLU-fused q4k prefill FFN projections (2026-11-30, the last mapped
    /// llama.cpp prefill delta): gate and up of the SAME activation in ONE
    /// mmq launch with silu(gate)*up applied in the writeback epilogue --
    /// the separate cutile silu_mul pass, its 3*m*n HBM round-trip, and
    /// the second launch's activation staging all disappear. Falls back to
    /// the caller's unfused path (returns None) unless BOTH weights are
    /// Q4K with n % 128 == 0, m > 16, and the fused J variant is loaded.
    /// Numerics: bit-identical to (mmq gate + mmq up + cutile silu_mul) by
    /// construction -- same per-matrix op sequence, silu in the cutile op
    /// class (probe-gated bitwise on-device). TEMPURA_NO_GLU_MMQ=1
    /// bisects; TEMPURA_Q4K_MMQ_GLU_J=64|128 and
    /// TEMPURA_Q4K_MMQ_GLU_SPLIT=<n>|0 tune the aspect.
    fn gemm_q4k_prefill_glu_batch(
        &self,
        a: &Arc<Tensor<f32>>,
        gate_name: &str,
        up_name: &str,
        m: usize,
    ) -> Option<Arc<Tensor<f32>>> {
        if std::env::var("TEMPURA_NO_GLU_MMQ").as_deref() == Ok("1") {
            return None;
        }
        if m <= 16 {
            return None;
        }
        let oxide = self.oxide_q4k_gemv.as_ref()?;
        if !oxide.uses_raw_gguf {
            return None;
        }
        let dwg = self.device_weights_q4k.get(gate_name)?;
        let dwu = self.device_weights_q4k.get(up_name)?;
        if dwg.n != dwu.n || dwg.k_blocks != dwu.k_blocks {
            return None;
        }
        let n = dwg.n;
        let k = dwg.k_blocks * Q4K_BLOCK_SIZE;
        if n % 128 != 0 || a.size() != m * k {
            return None;
        }
        // The unfused default is the mmq variant -- the fused path only
        // makes sense there (same class; the probe gates the pair).
        let sel = std::env::var("TEMPURA_Q4K_PREFILL_KERNEL").unwrap_or_default();
        if sel != "mmq" && sel != "" {
            return None;
        }
        // J/S calibration (fishtank, Llama-3.1-8B Q4_K_M exact pp128, the
        // 2026-12-01 sweep; same-session baseline 7691 tok/s):
        //   j64:  S1 7523 / S2 8185 / S3 8124
        //   j128: S1 8219 / S2 7976 / S3 8681-8728 / S4 8373 / S5 7994
        // j128 S=3 wins: the fused grid is (n/128, ceil(m/128)) = 112 CTAs
        // on 170 SMs (66% fill) -- S=3 fills it (336 CTAs, ~2 waves); the
        // unsplit j128 wins over S=2 (224 CTAs, 1.3 waves with a tail).
        let mut j = 128;
        let mut splits = 3usize;
        if let Ok(v) = std::env::var("TEMPURA_Q4K_MMQ_GLU_J") {
            if let Ok(p) = v.parse::<usize>() {
                if matches!(p, 64 | 128) {
                    j = p;
                }
            }
        }
        if !oxide.has_mmq_glu_batch(j) {
            if j == 128 && oxide.has_mmq_glu_batch(64) {
                j = 64;
            } else {
                return None;
            }
        }
        if let Ok(v) = std::env::var("TEMPURA_Q4K_MMQ_GLU_SPLIT") {
            if let Ok(p) = v.parse::<usize>() {
                splits = p;
            } else if v == "0" {
                splits = 1;
            }
        }
        splits = splits.min(dwu.k_blocks);
        let stream = self.matmul.stream();
        // silu output [m, n] compact -- the FFN's post-silu activation.
        // EXACT-SIZE discipline (silu_mul_device_scratch's): the buffer must
        // be exactly m*n, not merely >= m*n. The down_proj fast paths gate
        // on `a.size() == m * k` (gemm_q6k_prefill_mma128), and the f32
        // fallback derives its row stride from a.size()/m -- a grow-only
        // buffer makes every smaller-m call after a larger one fall to the
        // per-call host-dequant GEMM AND read wrong rows through the
        // garbage stride (found via MMLU's variable-m prompts, 2026-12-01:
        // 8.2 s/question + 58.0% vs 62.8% -- pp128/ppl's constant m never
        // exposed it).
        let out = {
            let mut scratch = self.prefill_silu_scratch.borrow_mut();
            if scratch.as_ref().is_none_or(|t| t.size() != m * n) {
                *scratch = Some(Arc::new(
                    api::zeros::<f32>(&[m * n])
                        .sync_on(stream)
                        .expect("q4k glu prefill output buffer alloc"),
                ));
            }
            scratch.as_ref().unwrap().clone()
        };
        let mut row = 0usize;
        while row < m {
            let rows = (m - row).min(128);
            // Shared-quantize group discipline (the unfused path's): the
            // cached qs/ds are keyed (activation ptr, row window, k).
            let (qs_use, ds_use) = {
                let key = (a.device_pointer().cu_deviceptr() as usize, row, k);
                let gen = self.quant_share_gen.get();
                let mut cache = self.quant_share_cache.borrow_mut();
                let entry = cache.entry(key).or_insert_with(|| QuantShareEntry::new(rows, k, &stream));
                if entry.qs.size() < rows * k / 4 || entry.ds.size() < rows * k.div_ceil(32) {
                    entry.grow(rows, k, &stream);
                }
                if entry.gen != gen {
                    oxide
                        .quantize_q8_1_window(a, row, &entry.qs, &entry.ds, rows, k)
                        .unwrap_or_else(|e| {
                            panic!("q4k glu prefill quantize rows {row}..{}: {e}", row + rows)
                        });
                    entry.gen = gen;
                }
                (entry.qs.clone(), entry.ds.clone())
            };
            let res = if splits > 1 {
                let (pg, pu) = {
                    let mut pool = self.nograph.borrow_mut();
                    // Keyed at the FIXED 128-row chunk cap (chunks are always
                    // <= 128 rows): keying at 128.min(m) would allocate one
                    // partials pair per DISTINCT m on variable-m workloads
                    // (MMLU: ~100 entries x ~34 MB).
                    let entry = pool
                        .q4k_mmq_glu_partials
                        .entry((splits, 128, n))
                        .or_insert_with(|| {
                            (
                                Arc::new(
                                    api::zeros::<f32>(&[splits * 128 * n])
                                        .sync_on(stream)
                                        .expect("glu pg alloc"),
                                ),
                                Arc::new(
                                    api::zeros::<f32>(&[splits * 128 * n])
                                        .sync_on(stream)
                                        .expect("glu pu alloc"),
                                ),
                            )
                        })
                        .clone();
                    entry
                };
                oxide.forward_mmq_glu_batch_d2d_rows_prequant(
                    a, row, &dwg.tensor, &dwu.tensor, &out, row, rows, n, dwg.k_blocks, &qs_use,
                    &ds_use, splits, &pg, &pu, j,
                )
            } else {
                // Unsplit still needs valid (unused) partial pointers.
                let (pg, pu) = {
                    let mut pool = self.nograph.borrow_mut();
                    pool.q4k_mmq_glu_partials
                        .entry((1, 128, n))
                        .or_insert_with(|| {
                            (
                                Arc::new(
                                    api::zeros::<f32>(&[128 * n])
                                        .sync_on(stream)
                                        .expect("glu pg alloc"),
                                ),
                                Arc::new(
                                    api::zeros::<f32>(&[128 * n])
                                        .sync_on(stream)
                                        .expect("glu pu alloc"),
                                ),
                            )
                        })
                        .clone()
                };
                oxide.forward_mmq_glu_batch_d2d_rows_prequant(
                    a, row, &dwg.tensor, &dwu.tensor, &out, row, rows, n, dwg.k_blocks, &qs_use,
                    &ds_use, 1, &pg, &pu, j,
                )
            };
            res.unwrap_or_else(|e| {
                panic!("q4k glu prefill batch rows {row}..{}: {e}", row + rows)
            });
            row += rows;
        }
        Some(out)
    }

    /// Prepare an m>1 activation for the host-dequant f32 fallback GEMM.
    ///
    /// The fallback GEMM runs at `k_pad` (next-pow2) columns with zero padding.
    /// Prefill callers feed the GPU fast paths COMPACT `[m, k]` activations
    /// (the FFN silu output, so the q6k batch kernel can consume it directly);
    /// when the fast paths decline, pad here on the host. An already-padded
    /// `[m, k_pad]` activation (attention/hidden rows) passes through.
    fn pad_prefill_activation_for_f32_gemm(
        &self,
        a: &Arc<Tensor<f32>>,
        m: usize,
        k: usize,
        k_pad: usize,
    ) -> Arc<Tensor<f32>> {
        if k_pad == k || a.size() == m * k_pad {
            // The f32 GEMM consumes rank-2 [m, k_pad]. Activations may arrive
            // rank-1 flat -- including h_pad-strided ones where h_pad == k_pad
            // (Phi h=3072 -> h_pad 4096): the layout already matches and the
            // weight's zero pad columns cancel the activation pad columns,
            // so only the rank needs fixing.
            return a
                .clone()
                .reshape(&[m, k_pad])
                .expect("pad_prefill_activation_for_f32_gemm: reshape failed")
                .into();
        }
        // Remaining cases: the activation's row stride differs from both k
        // and k_pad (e.g. [m, h_pad] against native k). Download once,
        // compact the valid k columns per row, zero-pad to k_pad.
        let stride = if a.size() % m == 0 { a.size() / m } else { k };
        debug_assert!(
            stride >= k,
            "prefill activation stride {stride} < k {k} (size {} m {m})",
            a.size()
        );
        let host = self.download_device_tensor(a);
        let mut padded = vec![0.0f32; m * k_pad];
        for r in 0..m {
            let src = r * stride;
            padded[r * k_pad..r * k_pad + k]
                .copy_from_slice(&host[src..src + k]);
        }
        self.to_device(&padded, m, k_pad)
    }

    /// The slotted quantized paths use pre-allocated scratch buffers with async dispatch,
    /// eliminating the two `sync_on` calls (allocation + kernel) per GEMV.
    /// For m > 1 (prefill): MXFP4 tensor-core GEMM (tiled Q4K/BF16 weights) or
    /// chunked sm120 q6k batch GEMV when the activation is layout-compatible;
    /// otherwise fall back to host-side dequantization + f32 GEMM.
    /// TEMPURA_NO_GPU_PREFILL=1 bisects both GPU fast paths off.
    fn gemm_any_d2d_slot(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        slot: usize,
    ) -> Arc<Tensor<f32>> {
        // prism.hadamard (Bonsai 2 folded weights): transform the activation
        // into the folded basis before the GEMM -- device-side twin of the
        // CPU qmm's rt.prepare (bit-equal transform, probe-gated). No-op
        // without a runtime (every non-Bonsai model).
        let a_hd;
        let a = if self.hadamard.is_some() {
            a_hd = self.hd_prepare(a, weight_name, m);
            &a_hd
        } else {
            a
        };
        // -- Decode (m == 1): on-GPU dequant GEMV with pre-allocated scratch ---
        // TEMPURA_DECODE_F32_GEMV=1 bisects the quantized GEMVs off: the step
        // runs through the exact f32 host-dequant GEMM (prefill-style) instead.
        let f32_decode = m == 1 && std::env::var("TEMPURA_DECODE_F32_GEMV").as_deref() == Ok("1");
        if m == 1 && !f32_decode && self.device_weights_q4k.contains_key(weight_name) {
            // TEMPURA_Q4K_BATCH_KERNEL=mma|streamk at m=1 (evaluation switch,
            // 2026-11-17): the tensor-core batch kernels are row-independent,
            // so m=1 through them is numerically IDENTICAL to m>=2 through
            // them -- the uniform-numerics requirement for any future
            // routing decision (all m or none; mixing with the kpar8 path
            // would break batch-composition invariance). Default (unset)
            // keeps the exact per-row kpar GEMV.
            let sel = std::env::var("TEMPURA_Q4K_BATCH_KERNEL").unwrap_or_default();
            let oxide_route = self.oxide_q4k_gemv.as_ref().filter(|o| o.uses_raw_gguf).filter(
                |o| {
                    if sel == "mma" {
                        o.has_mma_batch()
                    } else if sel == "streamk" {
                        o.has_streamk_batch()
                    } else {
                        false
                    }
                },
            );
            if let Some(oxide) = oxide_route {
                let dw = self.device_weights_q4k.get(weight_name).unwrap();
                let k = dw.k_blocks * Q4K_BLOCK_SIZE;
                let stream = self.matmul.stream();
                let (x_qs, x_ds, out) = {
                    let mut pool = self.nograph.borrow_mut();
                    let qs = pool
                        .q4k_batch_qs
                        .entry((k, 1))
                        .or_insert_with(|| {
                            Arc::new(
                                api::zeros::<u32>(&[k / 4])
                                    .sync_on(stream)
                                    .expect("gemm_any_d2d_slot: q4k m1 batch qs alloc"),
                            )
                        })
                        .clone();
                    let ds = pool
                        .q4k_batch_ds
                        .entry((k, 1))
                        .or_insert_with(|| {
                            Arc::new(
                                api::zeros::<u32>(&[k.div_ceil(32)])
                                    .sync_on(stream)
                                    .expect("gemm_any_d2d_slot: q4k m1 batch ds alloc"),
                            )
                        })
                        .clone();
                    let o = match pool.gemm_out.get(&(slot, dw.n, 1)) {
                        Some(buf) => buf.clone(),
                        None => {
                            let buf = Arc::new(
                                api::zeros::<f32>(&[dw.n])
                                    .sync_on(stream)
                                    .expect("gemm_any_d2d_slot: q4k m1 batch out alloc"),
                            );
                            pool.gemm_out.insert((slot, dw.n, 1), buf.clone());
                            buf
                        }
                    };
                    (qs, ds, o)
                };
                let res = if sel == "mma" {
                    oxide.forward_mma_batch_d2d_rows(
                        a, 0, &dw.tensor, &out, 0, 1, dw.n, dw.k_blocks, &x_qs, &x_ds,
                    )
                } else {
                    oxide.forward_streamk_batch_d2d_rows(
                        a, 0, &dw.tensor, &out, 0, 1, dw.n, dw.k_blocks, &x_qs, &x_ds,
                    )
                };
                res.unwrap_or_else(|e| {
                    panic!("gemm_any_d2d_slot: Q4K m1 batch GEMM {weight_name}: {e}")
                });
                return out;
            }
            return self.gemm_q4k_d2d_slot(a, weight_name, slot);
        }
        if m == 1 && self.device_weights_q6k.contains_key(weight_name) {
            return self.gemm_q6k_d2d_slot(a, weight_name, slot);
        }
        if m == 1 && self.device_weights_q2.contains_key(weight_name) {
            return self.gemm_q2_d2d_slot(a, weight_name, slot);
        }

        // -- Prefill (m > 1): GPU fast paths, then host-dequant fallback ------
        // MXFP4 tensor-core GEMM first (tiled Q4K/BF16/Q6K weights): the q6k
        // sm120 batch GEMV caps at 16 rows per launch and re-reads the full
        // weight matrix per chunk -- at m=128 it was 77% of prefill GPU time
        // (nsys, 2026-10-28).  Q6K weights without an MXFP4 conversion
        // (dimension edge cases) keep the q6k batch path, which preserves
        // Q6K precision; decode (m=1) always keeps the exact Q6K kpar GEMV.
        if m > 1 && std::env::var("TEMPURA_NO_GPU_PREFILL").as_deref() != Ok("1") {
            if let Some(out) = self.gemm_mxfp4_prefill(a, weight_name, m, slot) {
                return out;
            }
            if let Some(out) = self.gemm_q6k_prefill_batch(a, weight_name, m, slot) {
                return out;
            }
            // TEMPURA_PREFILL_PRECISION=exact: Q4K projections keep the
            // reference-class batch GEMM (default: the mma tensor-core
            // kernel, sum-order-only divergence; TEMPURA_Q4K_PREFILL_KERNEL
            // =kpar8 restores the bit-identical route) instead of falling to
            // the per-call host-dequant f32 GEMM (which re-downloads and
            // re-uploads the weight matrix every call).
            if prefill_precision_exact() {
                if let Some(out) = self.gemm_q4k_prefill_batch(a, weight_name, m, slot) {
                    return out;
                }
            }
        }
        if m > 1 || f32_decode {
            // Q4_K prefill: reconstruct f32 from GPU format (packed 42-u32 or raw GGUF 36-u32).
            if let Some(dw) = self.device_weights_q4k.get(weight_name) {
                let k = dw.k_blocks * Q4K_BLOCK_SIZE;
                let packed_host: Vec<u32> = Arc::clone(&dw.tensor)
                    .to_host_vec()
                    .sync_on(self.matmul.stream())
                    .expect("Q4_K packed download failed");
                // Detect format from block size: 42 u32 = packed, 36 u32 = raw GGUF.
                let total_blocks = dw.n * dw.k_blocks;
                let u32s_per_block = packed_host.len() / total_blocks;
                let raw_gguf = u32s_per_block == 36;
                let mut f32_weights = vec![0.0f32; dw.n * k];
                for row in 0..dw.n {
                    for blk in 0..dw.k_blocks {
                        let base = (row * dw.k_blocks + blk) * u32s_per_block;
                        let k_base = blk * Q4K_BLOCK_SIZE;
                        let (d, dmin, sc, m_sc) = if raw_gguf {
                            // Raw GGUF: u32[0]=f16(d)|f16(dmin)<<16, u32[1..4]=6-bit scales
                            let dd = packed_host[base];
                            let d_f16 = dd & 0xFFFF;
                            let dmin_f16 = (dd >> 16) & 0xFFFF;
                            let d_v = f16_bits_to_f32_inline(d_f16 as u16);
                            let dmin_v = f16_bits_to_f32_inline(dmin_f16 as u16);
                            let ps0 = packed_host[base + 1];
                            let ps1 = packed_host[base + 2];
                            let ps2 = packed_host[base + 3];
                            // Unpack 6-bit scales: sc[i]=ps[i]&0x3F for i=0..3,
                            //   sc[i+4]=((ps[i+8]&0xF)|((ps[i]>>6)<<4))&0x3F
                            // m[i]=ps[i+4]&0x3F, m[i+4]=((ps[i+8]>>4)|((ps[i+4]>>6)<<4))&0x3F
                            let byte =
                                |word: u32, i: u32| -> u32 { (word >> ((i % 4) * 8)) & 0xFF };
                            let mut sc_arr = [0u8; 8];
                            let mut m_arr = [0u8; 8];
                            for i in 0..4u32 {
                                let p0 = byte(ps0, i);
                                let p4 = byte(ps1, i);
                                let p8 = byte(ps2, i);
                                sc_arr[i as usize] = (p0 & 0x3F) as u8;
                                sc_arr[4 + i as usize] =
                                    (((p8 & 0x0F) | ((p0 >> 6) << 4)) & 0x3F) as u8;
                                m_arr[i as usize] = (p4 & 0x3F) as u8;
                                m_arr[4 + i as usize] =
                                    (((p8 >> 4) | ((p4 >> 6) << 4)) & 0x3F) as u8;
                            }
                            (d_v, dmin_v, sc_arr, m_arr)
                        } else {
                            // Packed format: d/dmin as f32 bits, scales as 8-bit pairs
                            let d_v = f32::from_bits(packed_host[base]);
                            let dmin_v = f32::from_bits(packed_host[base + 1]);
                            let mut sc_arr = [0u8; 8];
                            let mut m_arr = [0u8; 8];
                            for j in 0..4usize {
                                let sp = packed_host[base + 2 + j];
                                let mp = packed_host[base + 6 + j];
                                sc_arr[2 * j] = (sp & 0xFF) as u8;
                                sc_arr[2 * j + 1] = ((sp >> 8) & 0xFF) as u8;
                                m_arr[2 * j] = (mp & 0xFF) as u8;
                                m_arr[2 * j + 1] = ((mp >> 8) & 0xFF) as u8;
                            }
                            (d_v, dmin_v, sc_arr, m_arr)
                        };
                        let nibble_base = if raw_gguf { base + 4 } else { base + 10 };
                        for j in 0..4usize {
                            let sc_lo = sc[2 * j] as f32;
                            let sc_hi = sc[2 * j + 1] as f32;
                            let m_lo = m_sc[2 * j] as f32;
                            let m_hi = m_sc[2 * j + 1] as f32;
                            let d1 = d * sc_lo;
                            let m1 = dmin * m_lo;
                            let d2 = d * sc_hi;
                            let m2 = dmin * m_hi;
                            for l in 0..32usize {
                                let qs_word_idx = (j * 32 + l) / 4;
                                let byte_shift = ((j * 32 + l) % 4) * 8;
                                let qs_word = packed_host[nibble_base + qs_word_idx];
                                let byte_val = (qs_word >> byte_shift) & 0xFF;
                                let lo = (byte_val & 0xF) as f32;
                                let hi = (byte_val >> 4) as f32;
                                f32_weights[row * k + k_base + j * 64 + l] = d1 * lo - m1;
                                f32_weights[row * k + k_base + j * 64 + 32 + l] = d2 * hi - m2;
                            }
                        }
                    }
                }
                let k_pad = next_pow2(k.div_ceil(BK) * BK);
                let w_dev = self.to_device_padded(&f32_weights, dw.n, k, k_pad);
                let a_gemm = if m == 1 {
                    // f32_decode bisect: decode activations arrive rank-1.
                    let host = self.download_device_tensor(a);
                    self.to_device_padded(&host, 1, k, k_pad)
                } else {
                    self.pad_prefill_activation_for_f32_gemm(a, m, k, k_pad)
                };
                let out = self
                    .matmul
                    .forward_bt_device_to_device(&a_gemm, &w_dev, m, dw.n, k_pad)
                    .expect("gemm_any_d2d_slot Q4_K prefill GEMM failed");
                if m == 1 {
                    // f32_decode bisect: decode consumers expect a rank-1 [n]
                    // tensor; the f32 GEMM returns rank-2 with partition stride
                    // metadata that survives Arc-level reshape. Flatten via the
                    // host (eager mode only -- this switch requires DEBUG_NAN).
                    let host = self.download_device_tensor(&out);
                    return self.to_device_flat_padded(&host, 1, dw.n, dw.n);
                }
                return out;
            }

            // Q6_K prefill: reconstruct f32 from packed GPU format (53 u32/block, ql+qh).
            // (f32_decode bisect skips this: the m=1 activation arrives rank-1
            // and the q6k kpar GEMV is independently validated.)
            if m > 1 {
                if let Some(dw) = self.device_weights_q6k.get(weight_name) {
                    let k = dw.k_blocks * Q6K_QK;
                    let packed_host: Vec<u32> = Arc::clone(&dw.tensor)
                        .to_host_vec()
                        .sync_on(self.matmul.stream())
                        .expect("Q6K packed download failed");
                    let mut f32_weights = vec![0.0f32; dw.n * k];
                    for row in 0..dw.n {
                        for blk in 0..dw.k_blocks {
                            let base = (row * dw.k_blocks + blk) * Q6K_PACKED_U32S;
                            let d = f32::from_bits(packed_host[base]);
                            let k_base = blk * Q6K_QK;
                            for within in 0..256usize {
                                let half = within / 128;
                                let sub = (within % 128) / 32;
                                let l = within % 32;
                                let group = within / 16;

                                let sc_word = packed_host[base + 1 + group / 4];
                                let sc_byte = ((sc_word >> ((group % 4) * 8)) & 0xFF) as u8;
                                let sc = sc_byte as f32 - 128.0;

                                let ql_byte_idx = half * 64 + l + (sub % 2) * 32;
                                let ql_u32 = packed_host[base + 5 + ql_byte_idx / 4];
                                let ql_byte = ((ql_u32 >> ((ql_byte_idx % 4) * 8)) & 0xFF) as u8;
                                let lo = (ql_byte >> ((sub / 2) * 4)) & 0xF;

                                let qh_byte_idx = half * 32 + l;
                                let qh_u32 = packed_host[base + 37 + qh_byte_idx / 4];
                                let qh_byte = ((qh_u32 >> ((qh_byte_idx % 4) * 8)) & 0xFF) as u8;
                                let hi = (qh_byte >> (sub * 2)) & 0x3;

                                let q6 = lo | (hi << 4);
                                let idx = row * k + k_base + within;
                                f32_weights[idx] = d * sc * (q6 as f32 - 32.0);
                            }
                        }
                    }
                    let k_pad = next_pow2(k.div_ceil(BK) * BK);
                    let w_dev = self.to_device_padded(&f32_weights, dw.n, k, k_pad);
                    let a_gemm = self.pad_prefill_activation_for_f32_gemm(a, m, k, k_pad);
                    return self
                        .matmul
                        .forward_bt_device_to_device(&a_gemm, &w_dev, m, dw.n, k_pad)
                        .expect("gemm_any_d2d_slot Q6K prefill GEMM failed");
                }
            }

            // Q2_0 prefill: NATIVE rows kernel (per-row bit-identical to the
            // decode GEMV; the packed weights stay L1/L2-hot across the row
            // loop). Activation row pitch: rank-2 [m, stride] tensors carry
            // it in the shape; rank-1 flat tensors are exactly m rows of
            // size/m (the hybrid normed2/silu_padded layout). Falls through
            // to the host-dequant reconstruct when the oxide rows entry is
            // absent or the pitch inference does not hold.
            if m > 1 {
                if let Some(dw) = self.device_weights_q2.get(weight_name) {
                    let k = dw.k_blocks * Q2_0_QK;
                    let native = || -> Option<Arc<Tensor<f32>>> {
                        let oxide = self.oxide_q2_gemv.as_ref()?;
                        if !oxide.has_rows() {
                            return None;
                        }
                        let shape = a.shape();
                        let stride = if shape.len() == 2 && shape[0] as usize == m {
                            shape[1] as usize
                        } else if a.size() % m == 0 {
                            a.size() / m
                        } else {
                            return None;
                        };
                        if stride < k || a.size() < m * stride {
                            return None;
                        }
                        static ROUTE_LOGGED: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !ROUTE_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            eprintln!(
                                "[q2-gpu] prefill rows kernel active ({weight_name}: n={}, \
                                 k_blocks={}, m={m}, stride={stride})",
                                dw.n, dw.k_blocks
                            );
                        }
                        Some(
                            oxide
                                .forward_rows_d2d(a, &dw.tensor, dw.n, dw.k_blocks, m, stride)
                                .ok()?,
                        )
                    };
                    if let Some(out) = native() {
                        return out;
                    }
                }
            }

            // Q2_0 prefill fallback: reconstruct f32 from packed GPU format.
            if let Some(dw) = self.device_weights_q2.get(weight_name) {
                let k = dw.k_blocks * Q2_0_QK;
                let packed_host: Vec<u32> = Arc::clone(&dw.tensor)
                    .to_host_vec()
                    .sync_on(self.matmul.stream())
                    .expect("Q2_0 packed download failed");
                let mut f32_weights = vec![0.0f32; dw.n * k];
                for n in 0..dw.n {
                    for blk in 0..dw.k_blocks {
                        let base = (n * dw.k_blocks + blk) * Q2_0_PACKED_U32S;
                        let scale = f32::from_bits(packed_host[base]);
                        let k_base = blk * Q2_0_QK;
                        for word in 0..4usize {
                            let word_data = packed_host[base + 1 + word];
                            for bit_pair in 0..16usize {
                                let q = ((word_data >> (bit_pair * 2)) & 3) as i32 - 1;
                                let idx = n * k + k_base + word * 16 + bit_pair;
                                f32_weights[idx] = q as f32 * scale;
                            }
                        }
                    }
                }
                let k_pad = next_pow2(k.div_ceil(BK) * BK);
                let w_dev = self.to_device_padded(&f32_weights, dw.n, k, k_pad);
                let a_gemm = self.pad_prefill_activation_for_f32_gemm(a, m, k, k_pad);
                return self
                    .matmul
                    .forward_bt_device_to_device(&a_gemm, &w_dev, m, dw.n, k_pad)
                    .expect("gemm_any_d2d_slot Q2_0 prefill GEMM failed");
            }
        }
        // The plain-f32 tail consumes rank-2 [m, k_pad]; rank-1 flat
        // activations (silu / GDN norm_z outputs) need the rank fix --
        // pad_prefill_activation_for_f32_gemm does this for the host-dequant
        // arms (found by the GDN tiny-config test: inter_pad == inter left
        // the silu output rank-1).
        if m > 1 && a.shape().len() == 1 {
            let k_pad = self
                .device_weights
                .get(weight_name)
                .map(|dw| dw.k_pad)
                .unwrap_or(self.h_pad);
            let a2: Arc<Tensor<f32>> = a
                .clone()
                .reshape(&[m, k_pad])
                .expect("gemm_any_d2d_slot: rank fix reshape")
                .into();
            return self.gemm_d2d_slot(&a2, weight_name, m, slot);
        }
        // f32 fallthrough: the m=1 coalesced GEMV requires a RANK-2 [1, w]
        // operand, but the hybrid/GDN paths hand the gemm the flat rank-1
        // rmsnorm outputs (and hd_prepare's clean copy is rank-1 too).
        // Normalize the rank here -- every other m=1 consumer (the quant
        // slot GEMVs) reshapes internally and is rank-agnostic.
        let a_f32;
        let a = if m == 1 && a.shape().len() == 1 {
            let w = a.shape()[0] as usize;
            a_f32 = Arc::clone(a)
                .reshape(&[1, w])
                .expect("gemm_any_d2d_slot: m=1 rank-1 -> [1, w] reshape")
                .into();
            &a_f32
        } else {
            a
        };
        self.gemm_d2d_slot(a, weight_name, m, slot)
    }

    // -- inference -------------------------------------------------------------

    /// Full autoregressive forward pass with GPU-resident KV cache.
    ///
    /// Activations flow device-to-device across all projection GEMMs.
    /// RMSNorm and residual adds run entirely on device.  SiLU still runs on CPU.
    ///
    /// KV cache: K/V are held in the host mirror and passed directly to
    /// `flash_attn.forward`, skipping the redundant upload + immediate re-download
    /// that occurred when using `forward_device`.
    ///
    /// `hidden_dev` is kept on device throughout the layer loop -- uploaded once
    /// Capture or update+replay the CUDA graph for a single decode step.
    ///
    /// # Design
    ///
    /// The forward pass is captured once between `cuStreamBeginCapture` and
    /// `cuStreamEndCapture`.  The resulting template graph is then:
    ///
    /// - **First call**: instantiated with `cuGraphInstantiateWithFlags`.
    /// - **Subsequent calls**: patched with `cuGraphExecUpdate_v2` -- same topology,
    ///   updated kernel parameters (position, kv_len, KV-cache write offset).
    ///
    /// The embedding (which changes every step) is uploaded into the pre-allocated
    /// `d_embed` buffer BEFORE capture begins, so the graph can record the fixed
    /// device pointer while the content changes each step.
    ///
    /// After `cuGraphLaunch` + `stream.synchronize()` the logits are resident in
    /// `self.scratch[SLOT_LOGITS]` and are returned as a host Vec.
    fn forward_decode_with_graph(
        &self,
        embedding: &[f32],
        positions: &[u32],
        gpu_kv_cache: &mut CutileKvCache,
    ) -> Arc<Tensor<f32>> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();

        // -- Always: Upload embedding + scalars before capture or launch ------
        let embed_src: Vec<f32> = if self.h_pad == h {
            embedding.to_vec()
        } else {
            let mut v = vec![0.0f32; self.h_pad];
            v[..h].copy_from_slice(&embedding[..h]);
            v
        };
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                self.d_embed.device_pointer().cu_deviceptr(),
                embed_src.as_ptr(),
                self.h_pad,
                stream,
            )
            .expect("d_embed H->D copy failed");
        }

        // Write device scalars: kv_len, position, kv_write_offset.
        // These are read by device kernels at execution time so the graph is
        // topology-stable across steps (only these tiny H->D copies change).
        let kv_write_off = gpu_kv_cache.seq_len() as i32;
        // Bitcast i32 -> f32 so the cuTile kernel can recover via transmute.
        let kv_len_bits: f32 = f32::from_bits((kv_write_off + 1) as u32);
        let pos_bits: f32 = f32::from_bits(positions[0]);
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                self.d_kv_len.device_pointer().cu_deviceptr(),
                &kv_len_bits as *const f32,
                1,
                stream,
            )
            .expect("d_kv_len H->D copy failed");
            cuda_core::memcpy_htod_async::<f32>(
                self.d_positions.device_pointer().cu_deviceptr(),
                &pos_bits as *const f32,
                1,
                stream,
            )
            .expect("d_positions H->D copy failed");
            cuda_core::memcpy_htod_async::<i32>(
                self.d_kv_write_offset.device_pointer().cu_deviceptr(),
                &kv_write_off as *const i32,
                1,
                stream,
            )
            .expect("d_kv_write_offset H->D copy failed");
        }

        let mut graph_cache = self.cached_decode_graph.borrow_mut();

        if self.debug_nan_trace {
            // Numerical bisection mode: execute the step WITHOUT graph capture
            // so per-op D2H NaN checks inside forward_decode_inner are legal
            // (async D2H during stream capture is not).
            drop(graph_cache);
            let hidden_dev = self.d_embed.clone();
            self.forward_decode_inner(hidden_dev, positions, gpu_kv_cache, DecodeInnerMode::Wrapper);
            unsafe {
                stream.synchronize().expect("nan-trace stream sync failed");
            }
            let logits_arc = self.scratch.borrow()[SLOT_LOGITS]
                .clone()
                .expect("SLOT_LOGITS empty after nan-trace step");
            return logits_arc;
        }

        // Validate KV-cache device pointers before replay: a different cache
        // object (new session, fresh-cache bench verification pass) must
        // re-capture -- the graph bakes the cache pointers at capture time.
        // Pooled growth also re-captures: extend-in-place keeps the pointers
        // but outgrows the scratch/grid sized at capture time.
        {
            let kv_ptrs_stale = match *graph_cache {
                Some(ref dg) => {
                    (0..cfg.num_layers).any(|l| {
                        let (k, v) = gpu_kv_cache.kv_device_tensors(l).expect("wrapper session cache is f32");
                        k.device_pointer().cu_deviceptr() != dg.captured_k_ptrs[l]
                            || v.device_pointer().cu_deviceptr() != dg.captured_v_ptrs[l]
                    }) || gpu_kv_cache.capacity_gen() != dg.captured_capacity_gen
                }
                None => false,
            };
            if kv_ptrs_stale {
                eprintln!("[cuda_graph] KV cache ptrs changed -- re-capturing");
                *graph_cache = None;
            }
        }

        if let Some(ref decode_graph) = *graph_cache {
            // -- Subsequent steps: plain replay ---------------------------------
            // KV writes are handled by the scatter-write kernel inside the graph
            // (reads d_kv_write_offset at execution time -- no driver calls needed).
            // Attention kv_len is read from d_kv_len and the RoPE cos/sin row is
            // gathered by d2d_gather_row reading d_positions -- both at execution
            // time, so no kernel-node parameter patching is needed here.
            // NOTE: seq_len is advanced by the wrapper (kv.advance) after each
            // forward call -- do NOT advance again here (would double-count).

            // DIAGNOSTIC: read d_kv_len back from device to confirm H->D write landed
            if std::env::var("TEMPURA_DEBUG_KV_LEN").is_ok() {
                unsafe {
                    stream.synchronize().expect("diag sync");
                }
                let kv_len_host: Vec<f32> = Arc::clone(&self.d_kv_len)
                    .to_host_vec()
                    .sync_on(stream)
                    .expect("diag d2h");
                let kv_len_bits = kv_len_host[0].to_bits();
                eprintln!("[diag] d_kv_len bits={kv_len_bits:#010x} -> kv_len={kv_len_bits}");
            }
            unsafe {
                cuda_core::sys::cuGraphLaunch(decode_graph.cu_exec, cu_stream);
            }
            unsafe {
                stream
                    .synchronize()
                    .expect("stream sync after graph launch failed");
            }
            drop(graph_cache);
        } else {
            // -- First step: capture graph, instantiate, launch ----------------
            // Pre-allocate the attn-out pad buffer (m=1): the padding path
            // allocates, which is illegal during capture (DriverError 900).
            self.ensure_attn_pad_buf(1);
            self.ensure_residual_pad_bufs(1);
            // Drain v0.5.0's deferred frees before capturing (see
            // quiesce_retirement_before_capture).
            self.quiesce_retirement_before_capture(&stream);
            let relaxed = cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
            unsafe {
                stream
                    .begin_capture(relaxed)
                    .expect("cuStreamBeginCapture failed");
            }

            let hidden_dev = self.d_embed.clone();
            self.forward_decode_inner(hidden_dev, positions, gpu_kv_cache, DecodeInnerMode::Wrapper);

            let cu_graph = unsafe { stream.end_capture().expect("cuStreamEndCapture failed") };

            let mut cu_exec_uninit = MaybeUninit::<cuda_core::sys::CUgraphExec>::uninit();
            unsafe {
                cuda_core::sys::cuGraphInstantiateWithFlags(
                    cu_exec_uninit.as_mut_ptr(),
                    cu_graph,
                    0,
                );
            }
            let cu_exec = unsafe { cu_exec_uninit.assume_init() };
            // Pre-stage the graph on the device: cuGraphUpload moves upload
            // work out of cuGraphLaunch (the ~930-node decode graph's launch
            // was 122-139us of serialized host time per step, nsys 2026-10-29).
            let rc_up = unsafe { cuda_core::sys::cuGraphUpload(cu_exec, cu_stream) };
            if rc_up != 0 {
                eprintln!("[graph] cuGraphUpload rc={rc_up} (continuing; first launch uploads)");
            }

            // Record the KV-cache device pointers this graph was captured with.
            let captured_k_ptrs: Vec<u64> = (0..cfg.num_layers)
                .map(|l| {
                    gpu_kv_cache
                        .kv_device_tensors(l)
                            .expect("wrapper session cache is f32")
                        .0
                        .device_pointer()
                        .cu_deviceptr()
                })
                .collect();
            let captured_v_ptrs: Vec<u64> = (0..cfg.num_layers)
                .map(|l| {
                    gpu_kv_cache
                        .kv_device_tensors(l)
                            .expect("wrapper session cache is f32")
                        .1
                        .device_pointer()
                        .cu_deviceptr()
                })
                .collect();

            // cu_graph is kept alive inside DecodeGraph so node handles remain valid.
            *graph_cache = Some(DecodeGraph {
                cu_exec,
                cu_graph,
                device: Arc::new(stream.context().device()),
                captured_k_ptrs,
                captured_v_ptrs,
                captured_capacity_gen: gpu_kv_cache.capacity_gen(),
            });

            unsafe {
                cuda_core::sys::cuGraphLaunch(cu_exec, cu_stream);
            }
            unsafe {
                stream
                    .synchronize()
                    .expect("stream sync after first graph launch failed");
            }
            drop(graph_cache);
        }

        // Logits reside in SLOT_LOGITS -- return the DEVICE tensor; the
        // caller downloads (or runs the GPU greedy argmax on it).
        self.scratch.borrow()[SLOT_LOGITS]
            .clone()
            .expect("SLOT_LOGITS empty after graph launch")
    }

    /// Capture/replay the single-seq decode CUDA graph on a POOLED run
    /// (the serving m=1 route).
    ///
    /// Same machinery as [`Self::forward_decode_with_graph`] but for pooled
    /// serving runs: graphs are cached per RUN (keyed by the layer-0 K run
    /// base pointer + pool dtype tag) and validated against the current
    /// per-layer run base pointers on every call -- a growth realloc or a
    /// swap that moves the run re-captures; extend-in-place growth replays
    /// (nothing in this graph depends on capacity: kv_len / write offset /
    /// position are all device-read, the kpar attention grid is fixed).
    ///
    /// The captured composition honors the PooledM1 numerics contract:
    /// bit-identical to the generic no-graph batch path at m=1 (per-row
    /// kpar GEMVs, kpar attention twins, dtype scatter-write append).  A
    /// pooled graph is session-agnostic -- every per-step scalar is
    /// device-read -- so a run reused at the same base legitimately
    /// shares the graph.
    ///
    /// Returns the device logits tensor (SLOT_LOGITS), or None when
    /// capture fails (the caller falls back to the generic path) or when
    /// TEMPURA_DEBUG_NAN is active (the generic path carries the NaN
    /// instrumentation).
    fn forward_decode_with_graph_pooled(
        &self,
        embedding: &[f32],
        position: u32,
        gpu_kv_cache: &mut CutileKvCache,
    ) -> Option<Arc<Tensor<f32>>> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();

        if self.debug_nan_trace {
            return None;
        }

        // -- Always: upload embedding + scalars before capture or launch --
        let embed_src: Vec<f32> = if self.h_pad == h {
            embedding.to_vec()
        } else {
            let mut v = vec![0.0f32; self.h_pad];
            v[..h].copy_from_slice(&embedding[..h]);
            v
        };
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                self.d_embed.device_pointer().cu_deviceptr(),
                embed_src.as_ptr(),
                self.h_pad,
                stream,
            )
            .expect("d_embed H->D copy failed");
        }
        let kv_write_off = gpu_kv_cache.seq_len() as i32;
        let kv_len_bits: f32 = f32::from_bits((kv_write_off + 1) as u32);
        let pos_bits: f32 = f32::from_bits(position);
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                self.d_kv_len.device_pointer().cu_deviceptr(),
                &kv_len_bits as *const f32,
                1,
                stream,
            )
            .expect("d_kv_len H->D copy failed");
            cuda_core::memcpy_htod_async::<f32>(
                self.d_positions.device_pointer().cu_deviceptr(),
                &pos_bits as *const f32,
                1,
                stream,
            )
            .expect("d_positions H->D copy failed");
            cuda_core::memcpy_htod_async::<i32>(
                self.d_kv_write_offset.device_pointer().cu_deviceptr(),
                &kv_write_off as *const i32,
                1,
                stream,
            )
            .expect("d_kv_write_offset H->D copy failed");
        }

        // Run identity: layer-0 K base pointer + dtype tag.
        let dtype_tag = match gpu_kv_cache.kv_dtype() {
            crate::cutile_kv_cache::KvDtype::F32 => 0u8,
            crate::cutile_kv_cache::KvDtype::F16 => 1u8,
            crate::cutile_kv_cache::KvDtype::E4M3 => 2u8,
        };
        let (k0_base, _v0_base) = gpu_kv_cache.kv_device_base_ptrs(0);
        let key = (k0_base, dtype_tag);

        let mut graphs = self.pooled_decode_graphs.borrow_mut();
        if graphs.len() > 32 {
            // Cap: entries for freed runs accumulate silently (the model is
            // not notified when a run is freed); re-capture is cheap.
            graphs.clear();
        }
        // Validate every layer's run base pointers against the cached
        // graph (the key only pins layer 0).
        let stale = match graphs.get(&key) {
            Some(dg) => (0..cfg.num_layers).any(|l| {
                let (k, v) = gpu_kv_cache.kv_device_base_ptrs(l);
                k != dg.captured_k_ptrs[l] || v != dg.captured_v_ptrs[l]
            }),
            None => false,
        };
        if stale {
            eprintln!("[m1_graph] run ptrs changed -- re-capturing");
            graphs.remove(&key);
        }

        if let Some(dg) = graphs.get(&key) {
            // -- Subsequent steps: plain replay --------------------------------
            unsafe {
                cuda_core::sys::cuGraphLaunch(dg.cu_exec, cu_stream);
            }
            unsafe {
                stream
                    .synchronize()
                    .expect("stream sync after m=1 graph launch failed");
            }
        } else {
            // -- First step on this run: capture, instantiate, launch --------
            self.ensure_attn_pad_buf(1);
            self.ensure_residual_pad_bufs(1);
            self.quiesce_retirement_before_capture(&stream);
            let relaxed =
                cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
            unsafe {
                stream
                    .begin_capture(relaxed)
                    .expect("m=1 cuStreamBeginCapture failed");
            }

            let hidden_dev = self.d_embed.clone();
            self.forward_decode_inner(
                hidden_dev,
                &[position],
                gpu_kv_cache,
                DecodeInnerMode::PooledM1,
            );

            let cu_graph = match unsafe { stream.end_capture() } {
                Ok(g) => g,
                Err(e) => {
                    eprintln!(
                        "[m1_graph] end_capture failed: {e:?} (falling back to generic path)"
                    );
                    return None;
                }
            };

            let mut cu_exec_uninit = MaybeUninit::<cuda_core::sys::CUgraphExec>::uninit();
            let rc = unsafe {
                cuda_core::sys::cuGraphInstantiateWithFlags(
                    cu_exec_uninit.as_mut_ptr(),
                    cu_graph,
                    0,
                )
            };
            if rc != 0 {
                eprintln!(
                    "[m1_graph] cuGraphInstantiateWithFlags rc={rc} (falling back to generic path)"
                );
                return None;
            }
            let cu_exec = unsafe { cu_exec_uninit.assume_init() };
            let rc_up = unsafe { cuda_core::sys::cuGraphUpload(cu_exec, cu_stream) };
            if rc_up != 0 {
                eprintln!("[m1_graph] cuGraphUpload rc={rc_up} (continuing; first launch uploads)");
            }

            // Record the run base pointers this graph was captured with.
            let captured_k_ptrs: Vec<u64> = (0..cfg.num_layers)
                .map(|l| gpu_kv_cache.kv_device_base_ptrs(l).0)
                .collect();
            let captured_v_ptrs: Vec<u64> = (0..cfg.num_layers)
                .map(|l| gpu_kv_cache.kv_device_base_ptrs(l).1)
                .collect();
            eprintln!(
                "[m1_graph] captured for run k0={k0_base:#x} dtype={dtype_tag} ({} layers)",
                cfg.num_layers
            );

            graphs.insert(
                key,
                DecodeGraph {
                    cu_exec,
                    cu_graph,
                    device: Arc::new(stream.context().device()),
                    captured_k_ptrs,
                    captured_v_ptrs,
                    // Informational only: this graph deliberately replays
                    // across capacity growth (see the field docs).
                    captured_capacity_gen: gpu_kv_cache.capacity_gen(),
                },
            );

            unsafe {
                cuda_core::sys::cuGraphLaunch(cu_exec, cu_stream);
            }
            unsafe {
                stream
                    .synchronize()
                    .expect("stream sync after first m=1 graph launch failed");
            }
        }
        drop(graphs);

        // Logits are mirrored into SLOT_LOGITS by lm_head_gemm (m=1).
        Some(
            self.scratch.borrow()[SLOT_LOGITS]
                .clone()
                .expect("SLOT_LOGITS empty after m=1 graph launch"),
        )
    }

    /// Refresh the CUDA-graph-stable RoPE cos/sin row buffers for the CURRENT
    /// position and report whether the graph rope path is usable.
    ///
    /// Enqueues two `d2d_gather_row` kernels on the matmul stream that copy
    /// table row `pos` into `d_rope_cos_row` / `d_rope_sin_row`, where `pos`
    /// is read from `d_positions` at EXECUTION time. Inside a CUDA graph
    /// capture these kernels are recorded once and re-gather the right row on
    /// every replay -- unlike `cutile_rope_from_table`'s `pos` host launch
    /// scalar, which the graph bakes at capture time and replays stale.
    ///
    /// Returns `false` (and gathers nothing) when the precomputed table does
    /// not cover `pos_hint` or the gather fails; the caller must then use the
    /// standard `forward_device_scratch` rope path. Callers that capture this
    /// into a graph must gate replay on `positions[0] < table_max_pos()` so
    /// replay-time positions stay in range (the gather clamps as defense in
    /// depth).
    fn rope_rows_graph_ready(&self, pos_hint: u32) -> bool {
        let Some((cos_ptr, sin_ptr, half, max_pos)) = self.cutile_rope.table_ptrs() else {
            return false;
        };
        if pos_hint as usize >= max_pos {
            return false;
        }
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();
        let pos_ptr = self.d_positions.device_pointer().cu_deviceptr();
        let cos_dst = self.d_rope_cos_row.device_pointer().cu_deviceptr();
        let sin_dst = self.d_rope_sin_row.device_pointer().cu_deviceptr();
        let res = self
            .kv_scatter_write
            .gather_row_by_device_pos(
                cos_ptr,
                cos_dst,
                pos_ptr,
                half as u32,
                max_pos as u32,
                cu_stream,
            )
            .and_then(|_| {
                self.kv_scatter_write.gather_row_by_device_pos(
                    sin_ptr,
                    sin_dst,
                    pos_ptr,
                    half as u32,
                    max_pos as u32,
                    cu_stream,
                )
            });
        if let Err(e) = res {
            eprintln!("[rope] gather_row_by_device_pos failed: {e}; using standard rope");
            return false;
        }
        true
    }

    /// Run the decode forward pass without CUDA graph capture.
    ///
    /// Used as a fallback when `cuGraphExecUpdate_v2` fails or when graph capture
    /// is not applicable (e.g. when padding mismatches require D->H sync inside
    /// the layer loop).
    fn forward_decode_nogpu(
        &self,
        embedding: &[f32],
        positions: &[u32],
        gpu_kv_cache: &mut CutileKvCache,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let h = cfg.hidden_size;

        // Write d_kv_len and d_positions so oxide kernels (e.g. oxide_decode_attn)
        // read the correct kv_len even in the no-graph fallback path.
        let stream = self.matmul.stream();
        let kv_len_val = (gpu_kv_cache.seq_len() as i32) + 1;
        let kv_len_bits: f32 = f32::from_bits(kv_len_val as u32);
        let pos_bits: f32 = f32::from_bits(positions[0]);
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                self.d_kv_len.device_pointer().cu_deviceptr(),
                &kv_len_bits as *const f32,
                1,
                stream,
            )
            .expect("forward_decode_nogpu d_kv_len H->D");
            cuda_core::memcpy_htod_async::<f32>(
                self.d_positions.device_pointer().cu_deviceptr(),
                &pos_bits as *const f32,
                1,
                stream,
            )
            .expect("forward_decode_nogpu d_positions H->D");
        }

        // Upload embedding to a fresh device tensor (normal non-graph path).
        let hidden_dev = self.to_device_flat_padded(embedding, 1, h, self.h_pad);
        self.forward_decode_inner(hidden_dev, positions, gpu_kv_cache, DecodeInnerMode::Wrapper);

        // Sync the stream and download logits from SLOT_LOGITS.
        let logits_arc = self.scratch.borrow()[SLOT_LOGITS]
            .clone()
            .expect("SLOT_LOGITS empty after forward_decode_inner");
        self.download_logits(&logits_arc)
    }

    /// TEMPURA_DEBUG_NAN helper: D2H a tensor and eprintln a NaN report.
    /// Only called when `debug_nan_trace` is set (never during graph capture).
    ///
    /// Also prints the NaN-tolerant bits_sum of the tensor: with
    /// TEMPURA_DEBUG_NAN=1, diffing the per-op sums between two otherwise
    /// identical runs localizes the first op whose output is
    /// allocation-history-dependent (read-before-write scratch).
    fn nan_report(&self, label: &str, t: &Arc<Tensor<f32>>) {
        let stream = self.matmul.stream();
        let v = t.to_host_vec().sync_on(stream).expect("nan-trace download");
        let n = v.iter().filter(|x| x.is_nan()).count();
        let bits_sum: u64 = v.iter().map(|x| x.to_bits() as u64).sum();
        if n > 0 {
            let first = v.iter().position(|x| x.is_nan()).unwrap_or(0);
            eprintln!(
                "[nan-trace] {label}: {n}/{} NaN (first at idx {first}) bits_sum={bits_sum}",
                v.len()
            );
        } else {
            eprintln!("[nan-trace] {label}: ok bits_sum={bits_sum}");
        }
        // Per-1k-element slice sums: localizes WHICH region of a diverging
        // tensor moves (stale tail vs whole-tensor difference).
        if std::env::var("TEMPURA_DEBUG_SLICES").is_ok() && v.len() > 1024 {
            let mut out = String::new();
            for (si, chunk) in v.chunks(1024).enumerate() {
                let s: u64 = chunk.iter().map(|x| x.to_bits() as u64).sum();
                out.push_str(&format!(" {si}:{s}"));
            }
            eprintln!("[nan-trace] {label} slices:{out}");
        }
    }

    /// Inner decode forward pass: layer loop + final norm + lm_head.
    ///
    /// `hidden_dev` is the pre-uploaded `[h_pad]` embedding tensor.  It may be
    /// `d_embed` (for the graph-capture path) or a freshly allocated tensor (for
    /// the fallback non-graph path).
    ///
    /// All GPU work is enqueued **asynchronously** on the matmul stream.  The
    /// caller is responsible for calling `stream.synchronize()` before reading
    /// any output.  After the call the logits tensor resides in
    /// `self.scratch[SLOT_LOGITS]`.
    ///
    /// During CUDA graph capture (`cuStreamBeginCapture` in progress) no GPU work
    /// executes -- API calls are only recorded.  The return value is a placeholder;
    /// real data is available after `cuGraphLaunch` + sync.
    fn forward_decode_inner(
        &self,
        mut hidden_dev: Arc<Tensor<f32>>,
        positions: &[u32],
        gpu_kv_cache: &mut CutileKvCache,
        mode: DecodeInnerMode,
    ) {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let inter = cfg.intermediate_size;
        let seq_len = 1usize;
        let shared_stream = self.matmul.stream();

        // Pre-build weight name strings for all layers.
        #[allow(clippy::type_complexity)]
        let layer_names: Vec<(
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
        )> = (0..cfg.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                )
            })
            .collect();

        // Refresh the graph-stable RoPE cos/sin rows once per step. The two
        // gather kernels read the position from d_positions at EXECUTION time,
        // so inside a CUDA graph they are captured once and re-gather the
        // correct table row on every replay. When the table does not cover the
        // position (or gathering fails), fall back to the standard rope path.
        let rope_graph = self.rope_rows_graph_ready(positions[0]);

        for layer in 0..cfg.num_layers {
            let (
                ref input_ln_name,
                ref post_ln_name,
                ref q_w_name,
                ref k_w_name,
                ref v_w_name,
                ref o_w_name,
                ref gate_w_name,
                ref up_w_name,
                ref down_w_name,
            ) = layer_names[layer];

            // EAGLE taps: hidden_dev here is the residual stream ENTERING
            // this layer == HF hidden_states[layer] -- the official EAGLE-3
            // stash point.  Capture-safe (stable src/dst pointers).
            self.eagle_tap_layer(0, layer, &hidden_dev, 1, self.h_pad, false);
            self.eagle_tap_layer(1, layer, &hidden_dev, 1, self.h_pad, false);
            self.eagle_tap_layer(2, layer, &hidden_dev, 1, self.h_pad, false);

            // Pre-attention RMSNorm (GPU, pre-allocated scratch).
            let input_ln_w_dev = self
                .norm_weights
                .get(input_ln_name)
                .expect("input_layernorm weight missing");
            let normed_dev = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    shared_stream,
                    hidden_dev.clone(),
                    input_ln_w_dev,
                    seq_len,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                    &mut self.pre_attn_norm_scratch.borrow_mut(),
                )
                .expect("pre-attention RMSNorm failed");
            if self.debug_nan_trace {
                self.nan_report(&format!("L{layer} input-hidden"), &hidden_dev);
                self.nan_report(&format!("L{layer} pre-attn-norm"), &normed_dev);
            }

            // Q / K / V projections (GPU, pre-allocated slots).
            //
            // Decode (seq_len=1) with oxide GEMVs: K and V run on `stream_kv` concurrently
            // with Q on `stream_main`.  For GQA models K/V are 4x smaller than Q and hide
            // behind Q's latency.  The fork/join events are captured by the CUDA graph in
            // RELAXED mode, so the concurrent topology is replayed on every graph execution.
            //
            // K and V use the f32 oxide GEMV (not the Q8 dp4a path) so that each writes into
            // its own pre-allocated slot tensor (SLOT_K / SLOT_V), avoiding the shared Q8
            // scratch buffer that would be clobbered by concurrent Q execution on stream_main.
            let (q_dev, k_dev, v_dev) =
                self.dispatch_qkv_multistream(&normed_dev, q_w_name, k_w_name, v_w_name, seq_len);
            if self.debug_nan_trace {
                self.nan_report(&format!("L{layer} q-proj"), &q_dev);
                self.nan_report(&format!("L{layer} k-proj"), &k_dev);
                self.nan_report(&format!("L{layer} v-proj"), &v_dev);
            }

            // RoPE (GPU, pre-allocated scratch; uses precomputed cos/sin table for seq_len=1).
            // Graph-stable path: the cos/sin row for the CURRENT position is
            // gathered into the one-row buffers by d2d_gather_row (reads
            // d_positions at execution time), so a captured graph replays with
            // the correct rotation for every position. `rope_graph` was
            // computed once before the layer loop.
            let q_rot_dev = if rope_graph {
                self.cutile_rope
                    .forward_device_scratch_graph(
                        &q_dev,
                        n_heads,
                        head_dim,
                        &self.d_rope_cos_row,
                        &self.d_rope_sin_row,
                        &mut self.q_rope_scratch.borrow_mut(),
                        shared_stream,
                    )
                    .expect("Q RoPE (graph rows) failed")
            } else {
                self.cutile_rope
                    .forward_device_scratch(
                        &q_dev,
                        positions,
                        seq_len,
                        n_heads,
                        head_dim,
                        cfg.rope_theta,
                        &mut self.q_rope_scratch.borrow_mut(),
                        shared_stream,
                    )
                    .expect("Q RoPE failed")
            };
            let k_rot_dev = if rope_graph {
                self.cutile_rope
                    .forward_device_scratch_graph(
                        &k_dev,
                        n_kv_heads,
                        head_dim,
                        &self.d_rope_cos_row,
                        &self.d_rope_sin_row,
                        &mut self.k_rope_scratch.borrow_mut(),
                        shared_stream,
                    )
                    .expect("K RoPE (graph rows) failed")
            } else {
                self.cutile_rope
                    .forward_device_scratch(
                        &k_dev,
                        positions,
                        seq_len,
                        n_kv_heads,
                        head_dim,
                        cfg.rope_theta,
                        &mut self.k_rope_scratch.borrow_mut(),
                        shared_stream,
                    )
                    .expect("K RoPE failed")
            };

            // Scatter-write K and V into the KV cache at the slot indicated by
            // d_kv_write_offset (read from device at execution time).  This is
            // graph-stable: the src/cache pointers are captured once; only the
            // value at d_kv_write_offset changes (updated via H->D before each step).
            // Dtype-aware (m=1 graph route): f16/e4m3 pools convert in-kernel
            // with the SAME bit-math as the generic append path's cast kernels
            // (cutile_cast_f32_f16/_e4m3) -- composition invariance requires
            // the pool bytes to be identical whichever path appended them.
            // kv_device_base_ptrs is run-base-shifted and dtype-erased: for
            // the wrapper's f32 base-0 cache it equals the whole-tensor
            // pointers, so Wrapper-mode behavior is unchanged.
            let kv_dim_u32 = (n_kv_heads * head_dim) as u32;
            let (k_run_base, v_run_base) = gpu_kv_cache.kv_device_base_ptrs(layer);
            let write_off_ptr = self.d_kv_write_offset.device_pointer().cu_deviceptr();
            let cu_stream_raw = shared_stream.cu_stream();
            let k_src_ptr = k_rot_dev.device_pointer().cu_deviceptr();
            let v_src_ptr = v_dev.device_pointer().cu_deviceptr();
            match gpu_kv_cache.kv_dtype() {
                crate::cutile_kv_cache::KvDtype::F32 => {
                    self.kv_scatter_write
                        .copy_with_device_offset(
                            k_src_ptr,
                            k_run_base,
                            write_off_ptr,
                            kv_dim_u32,
                            cu_stream_raw,
                        )
                        .expect("KV scatter-write K failed");
                    self.kv_scatter_write
                        .copy_with_device_offset(
                            v_src_ptr,
                            v_run_base,
                            write_off_ptr,
                            kv_dim_u32,
                            cu_stream_raw,
                        )
                        .expect("KV scatter-write V failed");
                }
                crate::cutile_kv_cache::KvDtype::F16 => {
                    self.kv_scatter_write
                        .copy_with_device_offset_f16(
                            k_src_ptr,
                            k_run_base,
                            write_off_ptr,
                            kv_dim_u32,
                            cu_stream_raw,
                        )
                        .expect("KV scatter-write K (f16) failed");
                    self.kv_scatter_write
                        .copy_with_device_offset_f16(
                            v_src_ptr,
                            v_run_base,
                            write_off_ptr,
                            kv_dim_u32,
                            cu_stream_raw,
                        )
                        .expect("KV scatter-write V (f16) failed");
                }
                crate::cutile_kv_cache::KvDtype::E4M3 => {
                    self.kv_scatter_write
                        .copy_with_device_offset_e4m3(
                            k_src_ptr,
                            k_run_base,
                            write_off_ptr,
                            kv_dim_u32,
                            cu_stream_raw,
                        )
                        .expect("KV scatter-write K (e4m3) failed");
                    self.kv_scatter_write
                        .copy_with_device_offset_e4m3(
                            v_src_ptr,
                            v_run_base,
                            write_off_ptr,
                            kv_dim_u32,
                            cu_stream_raw,
                        )
                        .expect("KV scatter-write V (e4m3) failed");
                }
            }
            gpu_kv_cache.mark_host_stale();

            // kv_len includes the token just appended.
            let kv_len = gpu_kv_cache.seq_len() + seq_len;

            // GPU decode attention (fused flash-attention, pre-allocated scratch).
            let scale = 1.0 / (head_dim as f32).sqrt();

            // Prefer oxide decode attention (kv_len read from device at execution
            // time -- correct CUDA graph replay without stale kv_len baking).
            let attn_out_dev = if let Some(ref oda) = self.oxide_decode_attn {
                let q_dim = n_heads * head_dim;
                let out_tensor = {
                    let mut scratch = self.attn_out_scratch.borrow_mut();
                    match scratch.take() {
                        Some(arc) => match Arc::try_unwrap(arc) {
                            Ok(t) => Arc::new(t.reshape(&[q_dim]).expect("attn out reshape")),
                            Err(arc_back) => {
                                *scratch = Some(arc_back);
                                Arc::new(
                                    cutile::api::zeros::<f32>(&[q_dim])
                                        .sync_on(shared_stream)
                                        .expect("attn out alloc"),
                                )
                            }
                        },
                        None => Arc::new(
                            cutile::api::zeros::<f32>(&[q_dim])
                                .sync_on(shared_stream)
                                .expect("attn out alloc"),
                        ),
                    }
                };
                if mode == DecodeInnerMode::PooledM1 {
                    // Serving m=1 graph route: the per-request kpar twins on
                    // the RUN base pointers, dispatched by pool dtype -- the
                    // EXACT kernels the generic no-graph path dispatches at
                    // m=1 (bit-identity; NEVER splitk here: its different
                    // reduce order breaks composition invariance).
                    let (k_base, v_base) = gpu_kv_cache.kv_device_base_ptrs(layer);
                    let res = if gpu_kv_cache.kv_f16() {
                        oda.forward_kpar_d2d_ptrs_f16(
                            &out_tensor, &q_rot_dev, k_base, v_base, &self.d_kv_len,
                            n_heads, n_kv_heads, head_dim, scale,
                        )
                    } else if gpu_kv_cache.kv_dtype()
                        == crate::cutile_kv_cache::KvDtype::E4M3
                    {
                        oda.forward_kpar_d2d_ptrs_e4m3(
                            &out_tensor, &q_rot_dev, k_base, v_base, &self.d_kv_len,
                            n_heads, n_kv_heads, head_dim, scale,
                        )
                    } else {
                        oda.forward_kpar_d2d_ptrs(
                            &out_tensor, &q_rot_dev, k_base, v_base, &self.d_kv_len,
                            n_heads, n_kv_heads, head_dim, scale,
                        )
                    };
                    res.expect("oxide decode attention kpar (pooled m=1) failed");
                } else {
                    // Wrapper mode: whole-tensor pointers (base-0 f32 cache).
                    // PooledM1 never reaches here (the m=1 route gates on
                    // oxide_decode_attn being present).
                    let (k_dev_full, v_dev_full) = gpu_kv_cache
                        .kv_device_tensors(layer)
                        .expect("wrapper session cache is f32");
                    // Split-K variant: grid (n_heads x 16) fills all SMs; the
                    // kpar fallback still beats the single-warp scan.
                    if let Some(ref splitk_scratch) = self.attn_splitk_scratch {
                        oda.forward_splitk_d2d(
                            &out_tensor,
                            &q_rot_dev,
                            &k_dev_full,
                            &v_dev_full,
                            &self.d_kv_len,
                            splitk_scratch,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            scale,
                        )
                        .expect("oxide decode attention splitk failed");
                    } else {
                        oda.forward_kpar_d2d(
                            &out_tensor,
                            &q_rot_dev,
                            &k_dev_full,
                            &v_dev_full,
                            &self.d_kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            scale,
                        )
                        .expect("oxide decode attention kpar failed");
                    }
                }
                self.attn_out_scratch
                    .borrow_mut()
                    .replace(out_tensor.clone());
                out_tensor
            } else {
                // cuTile fallback (no oxide attention): wrapper-only, whole
                // -tensor pointers.  PooledM1 gates on oxide_decode_attn.
                let (k_dev_full, v_dev_full) = gpu_kv_cache
                    .kv_device_tensors(layer)
                    .expect("wrapper session cache is f32");
                self.flash_attn
                    .decode_attention_device_scratch(
                        &q_rot_dev,
                        &k_dev_full,
                        &v_dev_full,
                        kv_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                        shared_stream,
                        &mut self.attn_out_scratch.borrow_mut(),
                    )
                    .expect("decode attention failed")
            };

            // Pad [q_dim] -> [1, q_pad] for O-projection (zero-copy reshape when equal).
            let attn_padded_dev = self.attn_out_to_oproj_device(&attn_out_dev, q_dim, self.q_pad);
            if self.debug_nan_trace {
                self.nan_report(&format!("L{layer} attn-out"), &attn_out_dev);
                self.nan_report(&format!("L{layer} q-rot"), &q_rot_dev);
            }

            // O-projection (GPU, pre-allocated slot).
            let o_dev = self.gemm_any_d2d_slot(&attn_padded_dev, o_w_name, seq_len, SLOT_O);

            // o_dev has h columns; pad to h_pad when h_pad > h (Qwen2.5:
            // 3584 -> 4096) via the capture-safe D->D path -- the raw
            // unpadded operand fails the add kernel's extent check and a
            // host round-trip would be illegal inside CUDA graph capture.
            let o_padded =
                self.pad_rows_device(&o_dev, h, self.h_pad, seq_len, &self.oproj_pad_scratch);

            // Gemma-2: norm the attention OUTPUT before the residual add
            // (GGUF post_attention_norm). The rmsnorm consumes h_pad-strided
            // rows (h valid, zero tail: the padded weight zeroes the tail).
            let o_normed = match self
                .norm_weights
                .get(&o_w_name.replace("o_proj.weight", "post_attention_norm.weight"))
                .filter(|_| std::env::var("TEMPURA_NO_GEMMA_POSTNORM").is_err())
            {
                Some(w) => self
                    .cutile_rmsnorm
                    .forward_device_fused_scratch(
                        shared_stream,
                        o_padded,
                        w,
                        seq_len,
                        h,
                        self.h_pad,
                        cfg.layer_norm_eps,
                        &mut self.attn_post_norm_scratch.borrow_mut(),
                    )
                    .expect("Gemma attn post-norm failed"),
                None => o_padded,
            };
            // The rmsnorm returns rank-2 [seq_len, h_pad]; the add kernel
            // partitions rank-1 operands. Oversized rank-1 tensors pass
            // through unreshaped: the shared Q6K kpar scratch is
            // max(inter, vocab)-sized and returned whole when n fits, and
            // the add reads only the first seq_len*h_pad elements via its
            // explicit count (found by the bench-real-model probe,
            // 2026-11-10: the unconditional reshape panicked on mixed-quant
            // Llama -- Q6K down_proj n=4096 vs the vocab-sized scratch).
            let o_normed: Arc<Tensor<f32>> = if o_normed.size() == seq_len * self.h_pad {
                o_normed
                    .clone()
                    .reshape(&[seq_len * self.h_pad])
                    .expect("Gemma attn post-norm reshape")
                    .into()
            } else {
                o_normed.clone()
            };

            // Post-attention residual add (GPU, pre-allocated scratch).
            hidden_dev = self.add_device_scratch(
                &hidden_dev,
                &o_normed,
                seq_len * self.h_pad,
                &mut self.post_attn_add_scratch.borrow_mut(),
            );
            if self.debug_nan_trace {
                self.nan_report(&format!("L{layer} o-proj"), &o_dev);
                self.nan_report(&format!("L{layer} post-attn-hidden"), &hidden_dev);
            }

            // Post-attention RMSNorm (GPU, pre-allocated scratch).
            let post_ln_w_dev = self
                .norm_weights
                .get(post_ln_name)
                .expect("post_attention_layernorm weight missing");
            let normed2_dev = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    shared_stream,
                    hidden_dev.clone(),
                    post_ln_w_dev,
                    seq_len,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                    &mut self.post_attn_norm_scratch.borrow_mut(),
                )
                .expect("post-attention RMSNorm failed");
            if self.debug_nan_trace {
                self.nan_report(&format!("L{layer} post-attn-norm"), &normed2_dev);
            }

            // FFN gate + up projections.
            // Decode path: try fused gate+up GEMV with inline SiLU (halves activation DRAM).
            // Prefill path (seq_len > 1) or non-Q4K: fall through to two separate GEMVs.
            // TEMPURA_NO_FUSED_SILU=1 bisects the fused kernel off (separate GEMVs).
            let fused_silu_disabled = std::env::var("TEMPURA_NO_FUSED_SILU")
                .map(|v| v == "1")
                .unwrap_or(false);
            let gate_silu_n_dev = if seq_len == 1
                && mode == DecodeInnerMode::Wrapper
                && !fused_silu_disabled
                // The fused kernel hard-codes SiLU -- Gemma GeGLU needs the
                // separate GEMVs + GELU gating below.
                && cfg.hidden_act != crate::config::HiddenAct::GeGLU
                && self.device_weights_q4k.contains_key(gate_w_name.as_str())
                && self.device_weights_q4k.contains_key(up_w_name.as_str())
                && self
                    .oxide_q4k_gemv
                    .as_ref()
                    .map(|o| o.has_sm120_fused_silu() || o.has_fused_silu())
                    .unwrap_or(false)
            {
                let oxide = self.oxide_q4k_gemv.as_ref().unwrap();
                let gdw = self.device_weights_q4k.get(gate_w_name.as_str()).unwrap();
                let udw = self.device_weights_q4k.get(up_w_name.as_str()).unwrap();
                let a_flat = Arc::clone(&normed2_dev)
                    .reshape(&[next_pow2(gdw.k_blocks * tempura_kernels::Q4K_BLOCK_SIZE)])
                    .expect("fused silu reshape failed");
                // Prefer sm_120 hand-tuned PTX (direct Blackwell codegen) over oxide sm_80.
                if oxide.has_sm120_fused_silu() {
                    oxide
                        .forward_sm120_fused_silu_d2d(
                            &a_flat,
                            &gdw.tensor,
                            &udw.tensor,
                            gdw.n,
                            gdw.k_blocks,
                        )
                        .expect("q4k_fused_silu_sm120 failed")
                } else {
                    oxide
                        .forward_fused_silu_dp4a_d2d(
                            &a_flat,
                            &gdw.tensor,
                            &udw.tensor,
                            gdw.n,
                            gdw.k_blocks,
                        )
                        .expect("q4k_fused_silu_dp4a failed")
                }
            } else {
                let gate_dev =
                    self.gemm_any_d2d_slot(&normed2_dev, gate_w_name, seq_len, SLOT_GATE);
                let up_dev = self.gemm_any_d2d_slot(&normed2_dev, up_w_name, seq_len, SLOT_UP);
                if self.debug_nan_trace {
                    self.nan_report(&format!("L{layer} gate-dev"), &gate_dev);
                    self.nan_report(&format!("L{layer} up-dev"), &up_dev);
                }
                // Gemma GeGLU: tanh-approx GELU gating, not SiLU.
                if cfg.hidden_act == crate::config::HiddenAct::GeGLU {
                    self.cutile_elementwise
                        .gelu_mul_device_scratch(
                            &gate_dev,
                            &up_dev,
                            seq_len,
                            inter,
                            &mut self.silu_out_scratch.borrow_mut(),
                            &shared_stream,
                        )
                        .expect("GELU-mul failed")
                } else {
                    self.cutile_elementwise
                        .silu_mul_device_scratch(
                            &gate_dev,
                            &up_dev,
                            seq_len,
                            inter,
                            &mut self.silu_out_scratch.borrow_mut(),
                            &shared_stream,
                        )
                        .expect("SiLU-mul failed")
                }
            };
            if self.debug_nan_trace {
                self.nan_report(&format!("L{layer} gate-silu"), &gate_silu_n_dev);
            }

            // FFN down projection.
            // When inter_pad == inter (power-of-2 models) no padding is needed.
            let gate_silu_dev = if self.inter_pad == inter {
                gate_silu_n_dev
            } else {
                // GPU-side zero-padding: D->D copy of `inter` elements into a pre-zeroed
                // `inter_pad` scratch.  Eliminates the D->H stream sync that was here before.
                // Positions 0..inter are overwritten; inter..inter_pad remain 0 from init.
                let pad_arc = self
                    .down_proj_pad_scratch
                    .borrow_mut()
                    .take()
                    .and_then(|arc| Arc::try_unwrap(arc).ok())
                    .unwrap_or_else(|| {
                        api::zeros::<f32>(&[self.inter_pad])
                            .sync_on(shared_stream)
                            .expect("down_proj_pad: fallback alloc failed")
                    });
                unsafe {
                    cuda_core::memcpy_dtod_async::<f32>(
                        pad_arc.device_pointer().cu_deviceptr(),
                        gate_silu_n_dev.device_pointer().cu_deviceptr(),
                        inter * seq_len,
                        shared_stream,
                    )
                    .expect("down_proj_pad D->D copy failed");
                }
                let result = Arc::new(pad_arc);
                *self.down_proj_pad_scratch.borrow_mut() = Some(result.clone());
                result
            };
            let down_dev = self.gemm_any_d2d_slot(&gate_silu_dev, down_w_name, seq_len, SLOT_DOWN);

            // When h_pad == h (power-of-2 models) no padding is needed.
            // Otherwise the capture-safe D->D pad -- the host round-trip this
            // replaced syncs the stream and allocates, both illegal inside
            // CUDA graph capture (h != h_pad models capture-broke here).
            let down_padded =
                self.pad_rows_device(&down_dev, h, self.h_pad, seq_len, &self.down_pad_scratch);

            // Gemma-2: norm the FFN OUTPUT before the residual add (GGUF
            // post_ffw_norm) -- h_pad-strided rows, h valid.
            let down_normed = match self
                .norm_weights
                .get(&down_w_name.replace("down_proj.weight", "post_ffw_norm.weight"))
                .filter(|_| std::env::var("TEMPURA_NO_GEMMA_POSTNORM").is_err())
            {
                Some(w) => self
                    .cutile_rmsnorm
                    .forward_device_fused_scratch(
                        shared_stream,
                        down_padded,
                        w,
                        seq_len,
                        h,
                        self.h_pad,
                        cfg.layer_norm_eps,
                        &mut self.ffn_post_norm_scratch.borrow_mut(),
                    )
                    .expect("Gemma ffn post-norm failed"),
                None => down_padded,
            };
            let down_normed: Arc<Tensor<f32>> = if down_normed.size() == seq_len * self.h_pad {
                down_normed
                    .clone()
                    .reshape(&[seq_len * self.h_pad])
                    .expect("Gemma ffn post-norm reshape")
                    .into()
            } else {
                // Oversized shared Q6K kpar scratch: the add kernel reads
                // only the first seq_len*h_pad elements via its explicit
                // count (pre-Gemma contract).
                down_normed.clone()
            };

            // Post-FFN residual add (GPU, pre-allocated scratch).
            hidden_dev = self.add_device_scratch(
                &hidden_dev,
                &down_normed,
                seq_len * self.h_pad,
                &mut self.ffn_add_scratch.borrow_mut(),
            );
            if self.debug_nan_trace {
                self.nan_report(&format!("L{layer} down-proj"), &down_normed);
                self.nan_report(&format!("L{layer} post-ffn-hidden"), &hidden_dev);
            }
        }

        // -- Final norm + lm_head ---------------------------------------------
        // For seq_len=1 hidden_dev IS the last token -- no D->H download or
        // H->D re-upload needed.
        let final_norm_w_dev = self
            .norm_weights
            .get("model.norm.weight")
            .expect("model.norm.weight missing");
        let last_dev = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                shared_stream,
                hidden_dev,
                final_norm_w_dev,
                1,
                h,
                self.h_pad,
                cfg.layer_norm_eps,
                &mut self.final_norm_scratch.borrow_mut(),
            )
            .expect("final RMSNorm failed");
        if self.debug_nan_trace {
            self.nan_report("final-norm", &last_dev);
        }

        // lm_head GEMV -- result stored in SLOT_LOGITS (pre-allocated) or the
        // kpar output scratch (quantized heads, m=1).
        let logits_dev = self.lm_head_gemm(&last_dev, 1, SLOT_LOGITS);
        if self.debug_nan_trace {
            self.nan_report("lm_head", &logits_dev);
        }
    }

    /// before the loop and downloaded once after to extract the last token for
    /// the final norm + lm_head.
    ///
    /// The caller is responsible for calling `gpu_kv_cache.advance(token_ids.len())`
    /// and incrementing the session position after this returns.
    /// Greedy-decode fast path: runs the decode CUDA graph and computes the
    /// argmax ON DEVICE (one small kernel + a 4-byte download) instead of
    /// downloading the full logits vector (513KB + CPU argmax, ~90-140us of
    /// serialized host time per token). Returns None when the fast path is
    /// unavailable (non-decode call, graph gates failed, argmax kernel not
    /// loaded, or the first call of a sequence which is prefill-shaped) --
    /// the caller falls back to forward() + CPU argmax. Tie-breaking
    /// matches the CPU argmax exactly (Rust max_by: last max wins).
    pub fn forward_greedy(
        &self,
        position: usize,
        token_ids: &[u32],
        qweights: &QuantizedWeights,
        gpu_kv_cache: &mut CutileKvCache,
    ) -> Option<u32> {
        assert!(
            !self.is_hybrid,
            "hybrid models must route through forward_hybrid (host-bridged layers)"
        );
        let cfg = &self.config;
        let h = cfg.hidden_size;
        if token_ids.len() != 1
            || self.greedy_argmax.is_none()
            || self.greedy_out.is_none()
            || cfg.use_alibi
            || cfg.gemma4.is_some()
            || cfg.mla.is_some()
            || !gpu_kv_cache.has_device_kv()
            || self.oxide_decode_attn.is_none()
            || position >= self.cutile_rope.table_max_pos()
            || std::env::var("TEMPURA_FORCE_PREFILL_M1").as_deref() == Ok("1")
            || position == 0
        {
            return None;
        }
        // Same prelude as forward(): embedding lookup for the single token.
        let embed = qweights
            .get_f32("model.embed_tokens.weight")
            .expect("model.embed_tokens.weight not found");
        let tok = token_ids[0] as usize;
        let mut hidden = embed[tok * h..(tok + 1) * h].to_vec();
        if cfg.embedding_scale {
            let scale = (h as f32).sqrt();
            for v in &mut hidden {
                *v *= scale;
            }
        }
        let positions = vec![position as u32];
        let logits_arc = self.forward_decode_with_graph(&hidden, &positions, gpu_kv_cache);

        // GPU argmax: zero the packed u64 output, launch, read the index.
        let ga = self.greedy_argmax.as_ref().unwrap();
        let out = self.greedy_out.as_ref().unwrap();
        let stream = self.matmul.stream();
        unsafe {
            cuda_core::sys::cuMemsetD32Async(
                out.device_pointer().cu_deviceptr(),
                0,
                2,
                stream.cu_stream(),
            );
        }
        ga.launch(&logits_arc, out, cfg.vocab_size).ok()?;
        let packed = out.to_host_vec().sync_on(stream).ok()?;
        if packed.len() < 2 {
            return None;
        }
        Some(packed[0])
    }

    /// Gemma-4 text forward (GPU): the validated CPU semantics
    /// (`forward_gemma4_quantized`) wired onto the existing GPU machinery
    /// -- per-layer GEMMs through `gemm_any_d2d_slot` (Q4K/Q6K/f32, the
    /// same exact-class kernels the Llama path uses), the block-rmsnorm
    /// primitive for the per-head q/k/V norms and the PLE projection norm,
    /// split-half RoPE (SWA: full rotation at theta_swa; full layers:
    /// pair-frozen at rot_pairs via `forward_device_scratch_freeze`), and
    /// the paged flash attention with the SWA window.
    ///
    /// KV layout: ONE uniform pool at n_kv*max(head_dim); SWA-layer K/V/q
    /// rows are zero-padded up to head_dim_full (`cutile_pad_blocks`) and
    /// the attention output compacted back (`cutile_gather_blocks`) -- the
    /// padded tails contribute exact zeros to every dot product. KV-shared
    /// layers read another layer's slot (`layer_kv_slot`), no K/V of their
    /// own. Attention scale is cfg-driven (=1.0 on Gemma-4).
    ///
    /// v1 scope: eager (no CUDA graphs), decode runs the same loop at m=1,
    /// the f32 KV pool only, single-sequence; batch decode falls back to
    /// per-row `forward` calls (see `forward_batch_decode_greedy`).
    #[allow(clippy::too_many_arguments)]
    fn forward_gemma4(
        &self,
        position: usize,
        token_ids: &[u32],
        qw: &QuantizedWeights,
        gpu_kv_cache: &mut CutileKvCache,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let g4s = self.g4.as_ref().expect("forward_gemma4: g4 state missing");
        let g4x = cfg.gemma4.as_ref().unwrap();
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let seq_len = token_ids.len();
        let eps = cfg.layer_norm_eps;
        let ple = g4x.ple_dim;
        let n_layers = cfg.num_layers;
        let ple_total = ple * n_layers;
        let hds = g4x.head_dim_swa;
        let hdf = g4x.head_dim_full;
        let stream = self.matmul.stream();
        debug_assert!(
            self.h_pad == h,
            "gemma-4 GPU path: h={h} not BK-aligned (h_pad={}) -- unsupported shape",
            self.h_pad
        );

        assert!(
            gpu_kv_cache.kv_f32(),
            "gemma-4 GPU path requires the f32 KV pool (TEMPURA_KV_DTYPE unset)"
        );
        if position == 0 {
            gpu_kv_cache.reset();
        }
        if !gpu_kv_cache.can_append_device(seq_len) {
            panic!(
                "gemma-4 GPU: KV pool cannot hold {seq_len} more tokens \
                 (cap {}); raise TEMPURA_KV_POOL_TOKENS",
                gpu_kv_cache.gpu_capacity_tokens()
            );
        }

        // --- embedding (CPU lookup, sqrt(h) Gemma scale) -------------------
        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            qw.embed_token(tok, h, &mut hidden[t * h..(t + 1) * h]);
        }
        let emb_scale = (h as f32).sqrt();
        for v in hidden.iter_mut() {
            *v *= emb_scale;
        }
        let mut hidden_dev = self.to_device_flat_padded(&hidden, seq_len, h, self.h_pad);

        // --- PLE per-layer input (from the INITIAL embedding, once) -------
        // inp[t][l][:] = rms_norm(W_proj @ emb_t) * (w/sqrt2)
        //               + sqrt(ple/2) * ple_table[tok]
        let ple_in: Option<Arc<Tensor<f32>>> = if ple > 0 {
            let cache_hit = g4s
                .ple_indevice
                .borrow()
                .as_ref()
                .is_some_and(|(toks, _)| toks.as_slice() == token_ids);
            Some(if cache_hit {
                g4s.ple_indevice.borrow().as_ref().unwrap().1.clone()
            } else {
                // ple table rows (host dequant, the sqrt(ple/2) fold).
                let tok_scale = (ple as f32 / 2.0).sqrt();
                let mut ple_tok = vec![0.0f32; seq_len * ple_total];
                if let Some((dtype, bytes)) = qw.get_typed("model.per_layer_token_embd.weight") {
                    let row_bytes =
                        tempura_kernels::ggml::quantize::quantized_row_size(ple_total, dtype);
                    for (t, &tok) in token_ids.iter().enumerate() {
                        let off = tok as usize * row_bytes;
                        let row = &bytes[off..off + row_bytes];
                        let dst = &mut ple_tok[t * ple_total..(t + 1) * ple_total];
                        assert!(
                            crate::gguf_loader::dequant_table_row(dtype, row, dst, ple_total),
                            "gemma-4 GPU: PLE table row dequant failed ({dtype:?})"
                        );
                        for v in dst.iter_mut() {
                            *v *= tok_scale;
                        }
                    }
                } else if let Some(table) = qw.get_f32("model.per_layer_token_embd.weight") {
                    for (t, &tok) in token_ids.iter().enumerate() {
                        let off = tok as usize * ple_total;
                        let dst = &mut ple_tok[t * ple_total..(t + 1) * ple_total];
                        dst.copy_from_slice(&table[off..off + ple_total]);
                        for v in dst.iter_mut() {
                            *v *= tok_scale;
                        }
                    }
                } else {
                    panic!("gemma-4 GPU: missing per_layer_token_embd");
                }
                let proj = self.g4_gemm_ple(
                    &self.g4_gemm_in(&hidden_dev, h, seq_len, "model.per_layer_model_proj.weight"),
                    "model.per_layer_model_proj.weight",
                    seq_len,
                );
                // Block rmsnorm over each [ple] slice: eps*h (the folded
                // projection scale) and the 1/sqrt2-folded weights.
                let proj_norm_w = self
                    .norm_weights
                    .get("model.per_layer_proj_norm.weight")
                    .expect("gemma-4 GPU: per_layer_proj_norm not uploaded");
                let normed = self
                    .cutile_rmsnorm
                    .forward_device_fused_scratch(
                        stream,
                        Self::g4_flat(&proj),
                        proj_norm_w,
                        seq_len * n_layers,
                        ple,
                        ple,
                        eps * h as f32,
                        &mut g4s.ple_norm.borrow_mut(),
                    )
                    .expect("gemma-4 GPU: PLE proj norm failed");
                let tok_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(ple_tok))
                    .sync_on(stream)
                    .expect("gemma-4 GPU: PLE table upload failed")
                    .into();
                let summed = {
                    let mut bufs = g4s.add_bufs.borrow_mut();
                    let e = bufs.entry(seq_len * ple_total).or_insert(None);
                    self.add_device_scratch(&Self::g4_flat(&normed), &tok_dev, seq_len * ple_total, e)
                };
                *g4s.ple_indevice.borrow_mut() = Some((token_ids.to_vec(), summed.clone()));
                summed
            })
        } else {
            None
        };

        let positions: Vec<u32> = (position..position + seq_len)
            .map(|p| p as u32)
            .collect();
        let attn_scale = cfg.layer_attn_scale(hdf);

        for layer in 0..n_layers {
            let p = format!("model.layers.{layer}");
            let sliding = cfg.layer_is_sliding(layer);
            let has_kv = cfg.layer_has_own_kv(layer);
            let slot = cfg.layer_kv_slot(layer);
            let hd = cfg.layer_head_dim(layer);
            let q_dim_l = n_heads * hd;
            let kv_dim_l = n_kv_heads * hd;
            let inter_l = cfg.layer_ffn_size(layer);

            // -- pre-attention norm -----------------------------------------
            let normed_dev = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    hidden_dev.clone(),
                    self.norm_weights
                        .get(&format!("{p}.input_layernorm.weight"))
                        .unwrap(),
                    seq_len,
                    h,
                    self.h_pad,
                    eps,
                    &mut self.prefill_pre_attn_norm_scratch.borrow_mut(),
                )
                .expect("gemma-4 GPU: pre-attention norm failed");

            // -- Q + per-head q_norm -----------------------------------------
            let q_dev = self.gemm_any_d2d_slot(
                &self.g4_gemm_in(&normed_dev, h, seq_len, &format!("{p}.self_attn.q_proj.weight")),
                &format!("{p}.self_attn.q_proj.weight"),
                seq_len,
                SLOT_Q,
            );
            let q_dev = self.g4_head_norm(
                &q_dev,
                &format!("{p}.self_attn.q_norm.weight"),
                seq_len,
                n_heads,
                hd,
                eps,
                if sliding {
                    &g4s.qnorm_swa
                } else {
                    &g4s.qnorm_full
                },
            );

            // -- K/V on layers that own a slot --------------------------------
            let (k_final, v_final, q_rot) = if has_kv {
                self.quant_share_active.set(true);
                let k_dev = self.gemm_any_d2d_slot(
                    &self.g4_gemm_in(&normed_dev, h, seq_len, &format!("{p}.self_attn.k_proj.weight")),
                    &format!("{p}.self_attn.k_proj.weight"),
                    seq_len,
                    SLOT_K,
                );
                let v_name = format!("{p}.self_attn.v_proj.weight");
                let v_dev = if self.g4_has_tensor(&v_name) {
                    self.gemm_any_d2d_slot(
                        &self.g4_gemm_in(&normed_dev, h, seq_len, &v_name),
                        &v_name,
                        seq_len,
                        SLOT_V,
                    )
                } else {
                    // use_alternative_attention: V := K (pre-rope,
                    // pre-k_norm -- the CPU path's fallback).
                    k_dev.clone()
                };
                self.quant_share_active.set(false);
                self.quant_share_gen.set(self.quant_share_gen.get() + 1);

                let k_dev = self.g4_head_norm(
                    &k_dev,
                    &format!("{p}.self_attn.k_norm.weight"),
                    seq_len,
                    n_kv_heads,
                    hd,
                    eps,
                    if sliding {
                        &g4s.knorm_swa
                    } else {
                        &g4s.knorm_full
                    },
                );
                let v_dev = self.g4_head_norm(
                    &v_dev,
                    if sliding {
                        "g4.vnorm_ones_swa"
                    } else {
                        "g4.vnorm_ones_full"
                    },
                    seq_len,
                    n_kv_heads,
                    hd,
                    eps,
                    if sliding {
                        &g4s.vnorm_swa
                    } else {
                        &g4s.vnorm_full
                    },
                );

                // RoPE: SWA layers rotate fully at theta_swa; full layers
                // rotate the first rot_pairs pairs at the global theta.
                let theta = cfg.layer_rope_theta(layer);
                let (q_rot, k_rot) = if sliding {
                    let qr = self
                        .cutile_rope
                        .forward_device_scratch(
                            &Self::g4_flat(&q_dev),
                            &positions,
                            seq_len,
                            n_heads,
                            hds,
                            theta,
                            &mut g4s.rope_q_swa.borrow_mut(),
                            stream,
                        )
                        .expect("gemma-4 GPU: SWA q rope failed");
                    let kr = self
                        .cutile_rope
                        .forward_device_scratch(
                            &Self::g4_flat(&k_dev),
                            &positions,
                            seq_len,
                            n_kv_heads,
                            hds,
                            theta,
                            &mut g4s.rope_k_swa.borrow_mut(),
                            stream,
                        )
                        .expect("gemma-4 GPU: SWA k rope failed");
                    (qr, kr)
                } else {
                    let qr = self
                        .cutile_rope
                        .forward_device_scratch_freeze(
                            &Self::g4_flat(&q_dev),
                            &positions,
                            seq_len,
                            n_heads,
                            hdf,
                            theta,
                            g4x.rot_pairs_full,
                            &mut g4s.rope_q_full.borrow_mut(),
                            stream,
                        )
                        .expect("gemma-4 GPU: full q rope failed");
                    let kr = self
                        .cutile_rope
                        .forward_device_scratch_freeze(
                            &Self::g4_flat(&k_dev),
                            &positions,
                            seq_len,
                            n_kv_heads,
                            hdf,
                            theta,
                            g4x.rot_pairs_full,
                            &mut g4s.rope_k_full.borrow_mut(),
                            stream,
                        )
                        .expect("gemma-4 GPU: full k rope failed");
                    (qr, kr)
                };

                // Zero-pad SWA rows up to the uniform pool head dim.
                let (k_fin, v_fin) = if sliding {
                    let k_st = self.g4_take_buf(&g4s.k_stage, seq_len * g4s.kv_dim_pool);
                    let k_st = tempura_kernels::cutile_elementwise::pad_blocks_dev(
                        &Self::g4_flat(&k_rot),
                        k_st,
                        seq_len,
                        n_kv_heads,
                        hdf / hds,
                        hds,
                        stream,
                    )
                    .expect("gemma-4 GPU: k pad failed");
                    *g4s.k_stage.borrow_mut() = Some(k_st.clone());
                    let v_st = self.g4_take_buf(&g4s.v_stage, seq_len * g4s.kv_dim_pool);
                    let v_st = tempura_kernels::cutile_elementwise::pad_blocks_dev(
                        &Self::g4_flat(&v_dev),
                        v_st,
                        seq_len,
                        n_kv_heads,
                        hdf / hds,
                        hds,
                        stream,
                    )
                    .expect("gemma-4 GPU: v pad failed");
                    *g4s.v_stage.borrow_mut() = Some(v_st.clone());
                    (k_st, v_st)
                } else {
                    (k_rot, v_dev)
                };
                (Some(k_fin), Some(v_fin), q_rot)
            } else {
                // KV-shared layer: Q only, rope, attend over the source slot.
                let theta = cfg.layer_rope_theta(layer);
                let q_rot = if sliding {
                    self.cutile_rope
                        .forward_device_scratch(
                            &Self::g4_flat(&q_dev),
                            &positions,
                            seq_len,
                            n_heads,
                            hds,
                            theta,
                            &mut g4s.rope_q_swa.borrow_mut(),
                            stream,
                        )
                        .expect("gemma-4 GPU: SWA q rope failed")
                } else {
                    self.cutile_rope
                        .forward_device_scratch_freeze(
                            &Self::g4_flat(&q_dev),
                            &positions,
                            seq_len,
                            n_heads,
                            hdf,
                            theta,
                            g4x.rot_pairs_full,
                            &mut g4s.rope_q_full.borrow_mut(),
                            stream,
                        )
                        .expect("gemma-4 GPU: full q rope failed")
                };
                (None, None, q_rot)
            };

            if let (Some(k_fin), Some(v_fin)) = (&k_final, &v_final) {
                gpu_kv_cache
                    .append_device_gpu_only(slot, k_fin, v_fin, seq_len)
                    .expect("gemma-4 GPU: KV append failed");
            }
            let kv_len = gpu_kv_cache.seq_len() + seq_len;

            // -- attention (paged, windowed on SWA layers) --------------------
            let q_attn = if sliding {
                let buf = self.g4_take_buf(&g4s.q_pad_buf, seq_len * n_heads * hdf);
                let buf = tempura_kernels::cutile_elementwise::pad_blocks_dev(
                    &Self::g4_flat(&q_rot),
                    buf,
                    seq_len,
                    n_heads,
                    hdf / hds,
                    hds,
                    stream,
                )
                .expect("gemma-4 GPU: q pad failed");
                *g4s.q_pad_buf.borrow_mut() = Some(buf.clone());
                buf
            } else {
                q_rot
            };
            let (views, block_table, kv_len_dev) = gpu_kv_cache
                .paged_attn_inputs(slot, hdf, kv_len)
                .expect("gemma-4 GPU: paged_attn_inputs failed");
            let attn_flat = match views {
                crate::cutile_kv_cache::PagedAttnViews::F32(k_pool, v_pool) => self
                    .flash_attn
                    .prefill_attention_device_paged(
                        &q_attn,
                        &k_pool,
                        &v_pool,
                        &block_table,
                        &kv_len_dev,
                        seq_len,
                        kv_len,
                        n_heads,
                        n_kv_heads,
                        hdf,
                        attn_scale,
                        stream,
                        &mut self.prefill_attn_scratch.borrow_mut(),
                        cfg.layer_sliding_window(layer),
                    )
                    .expect("gemma-4 GPU: paged attention failed"),
                _ => panic!("gemma-4 GPU: non-f32 KV pool on the gemma-4 path"),
            };
            // Compact the SWA attention output back to n_heads*hds.
            let attn_compact = if sliding {
                let buf = self.g4_take_buf(&g4s.attn_gather_buf, seq_len * q_dim_l);
                let buf = tempura_kernels::cutile_elementwise::gather_blocks_dev(
                    &Self::g4_flat(&attn_flat),
                    buf,
                    seq_len,
                    n_heads,
                    hdf / hds,
                    hds,
                    stream,
                )
                .expect("gemma-4 GPU: attn gather failed");
                *g4s.attn_gather_buf.borrow_mut() = Some(buf.clone());
                buf
            } else {
                attn_flat
            };

            // -- o_proj + post norm + residual ---------------------------------
            let o_dev = self.gemm_any_d2d_slot(
                &self.g4_gemm_in(&attn_compact, q_dim_l, seq_len, &format!("{p}.self_attn.o_proj.weight")),
                &format!("{p}.self_attn.o_proj.weight"),
                seq_len,
                SLOT_O,
            );
            let o_padded = self.g4_pad_rows(&o_dev, h, self.h_pad, seq_len);
            let o_normed = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    o_padded,
                    self.norm_weights
                        .get(&format!("{p}.self_attn.post_attention_norm.weight"))
                        .unwrap(),
                    seq_len,
                    h,
                    self.h_pad,
                    eps,
                    &mut self.prefill_attn_post_norm_scratch.borrow_mut(),
                )
                .expect("gemma-4 GPU: attn post norm failed");
            hidden_dev = {
                let mut bufs = g4s.add_bufs.borrow_mut();
                let e = bufs.entry(seq_len * self.h_pad).or_insert(None);
                self.add_device_scratch(&hidden_dev, &Self::g4_flat(&o_normed), seq_len * self.h_pad, e)
            };

            // -- FFN (GeGLU, per-layer width) -----------------------------------
            let normed2_dev = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    hidden_dev.clone(),
                    self.norm_weights
                        .get(&format!("{p}.post_attention_layernorm.weight"))
                        .unwrap(),
                    seq_len,
                    h,
                    self.h_pad,
                    eps,
                    &mut self.prefill_post_attn_norm_scratch.borrow_mut(),
                )
                .expect("gemma-4 GPU: post-attention norm failed");
            self.quant_share_active.set(true);
            let gate_dev = self.gemm_any_d2d_slot(
                &self.g4_gemm_in(&normed2_dev, h, seq_len, &format!("{p}.mlp.gate_proj.weight")),
                &format!("{p}.mlp.gate_proj.weight"),
                seq_len,
                SLOT_GATE,
            );
            let up_dev = self.gemm_any_d2d_slot(
                &self.g4_gemm_in(&normed2_dev, h, seq_len, &format!("{p}.mlp.up_proj.weight")),
                &format!("{p}.mlp.up_proj.weight"),
                seq_len,
                SLOT_UP,
            );
            self.quant_share_active.set(false);
            self.quant_share_gen.set(self.quant_share_gen.get() + 1);
            let act = {
                let mut bufs = g4s.gelu_bufs.borrow_mut();
                let e = bufs.entry(seq_len * inter_l).or_insert(None);
                let out = self
                    .cutile_elementwise
                    .gelu_mul_device_scratch(
                        &Self::g4_flat(&gate_dev),
                        &Self::g4_flat(&up_dev),
                        seq_len,
                        inter_l,
                        e,
                        stream,
                    )
                    .expect("gemma-4 GPU: GeGLU failed");
                *e = Some(out.clone());
                out
            };
            let down_dev = self.gemm_any_d2d_slot(
                &self.g4_gemm_in(&act, inter_l, seq_len, &format!("{p}.mlp.down_proj.weight")),
                &format!("{p}.mlp.down_proj.weight"),
                seq_len,
                SLOT_DOWN,
            );
            let down_padded = self.g4_pad_rows(&down_dev, h, self.h_pad, seq_len);
            let ffn_normed = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    down_padded,
                    self.norm_weights
                        .get(&format!("{p}.mlp.post_ffw_norm.weight"))
                        .unwrap(),
                    seq_len,
                    h,
                    self.h_pad,
                    eps,
                    &mut self.prefill_ffn_post_norm_scratch.borrow_mut(),
                )
                .expect("gemma-4 GPU: ffn post norm failed");
            hidden_dev = {
                let mut bufs = g4s.add_bufs.borrow_mut();
                let e = bufs.entry(seq_len * self.h_pad).or_insert(None);
                self.add_device_scratch(&hidden_dev, &Self::g4_flat(&ffn_normed), seq_len * self.h_pad, e)
            };

            // -- PLE per-layer block --------------------------------------------
            if ple > 0 {
                let inp_gate = self.g4_gemm_ple(
                    &self.g4_gemm_in(&hidden_dev, h, seq_len, &format!("{p}.ple.inp_gate.weight")),
                    &format!("{p}.ple.inp_gate.weight"),
                    seq_len,
                );
                let ple_in = ple_in.as_ref().unwrap();
                let inp_slice = {
                    let buf = self.g4_take_buf(&g4s.ple_slice_buf, seq_len * ple);
                    let buf = tempura_kernels::cutile_elementwise::gather_cols_dev(
                        ple_in,
                        buf,
                        seq_len,
                        n_layers,
                        layer,
                        ple,
                        stream,
                    )
                    .expect("gemma-4 GPU: PLE slice gather failed");
                    *g4s.ple_slice_buf.borrow_mut() = Some(buf.clone());
                    buf
                };
                let g = {
                    let mut bufs = g4s.gelu_bufs.borrow_mut();
                    let e = bufs.entry(seq_len * ple).or_insert(None);
                    let out = self
                        .cutile_elementwise
                        .gelu_mul_device_scratch(
                            &Self::g4_flat(&inp_gate),
                            &inp_slice,
                            seq_len,
                            ple,
                            e,
                            stream,
                        )
                        .expect("gemma-4 GPU: PLE GeGLU failed");
                    *e = Some(out.clone());
                    out
                };
                let ple_out = self.g4_gemm_ple(
                    &self.g4_gemm_in(&g, ple, seq_len, &format!("{p}.ple.proj.weight")),
                    &format!("{p}.ple.proj.weight"),
                    seq_len,
                );
                let ple_padded = self.g4_pad_rows(&ple_out, h, self.h_pad, seq_len);
                let ple_normed = self
                    .cutile_rmsnorm
                    .forward_device_fused_scratch(
                        stream,
                        ple_padded,
                        self.norm_weights
                            .get(&format!("{p}.ple.post_norm.weight"))
                            .unwrap(),
                        seq_len,
                        h,
                        self.h_pad,
                        eps,
                        &mut self.prefill_attn_post_norm_scratch.borrow_mut(),
                    )
                    .expect("gemma-4 GPU: PLE post norm failed");
                hidden_dev = {
                    let mut bufs = g4s.add_bufs.borrow_mut();
                    let e = bufs.entry(seq_len * self.h_pad).or_insert(None);
                    self.add_device_scratch(&hidden_dev, &Self::g4_flat(&ple_normed), seq_len * self.h_pad, e)
                };
            }

            // -- layer_output_scale ----------------------------------------------
            if let Some(s) = g4s.layer_output_scales[layer] {
                let buf = self.g4_take_buf(&g4s.scale_buf, seq_len * self.h_pad);
                let buf = tempura_kernels::cutile_elementwise::scale_dev(
                    &hidden_dev,
                    buf,
                    seq_len * self.h_pad,
                    s,
                    stream,
                )
                .expect("gemma-4 GPU: layer_output_scale failed");
                *g4s.scale_buf.borrow_mut() = Some(buf.clone());
                hidden_dev = buf;
            }
        }

        // --- final norm + lm_head (+ softcap in download_logits) -------------
        let last_dev: Arc<Tensor<f32>> = if seq_len == 1 {
            hidden_dev.clone()
        } else {
            // D->D copy of the last token's hidden row (the generic path's
            // prefill_last_row buffer, same contract).
            let last_flat: Arc<Tensor<f32>> = {
                let mut lr = self.prefill_last_row.borrow_mut();
                match lr.take() {
                    Some(arc) => match Arc::try_unwrap(arc) {
                        Ok(tensor) => Arc::new(
                            tensor
                                .reshape(&[self.h_pad])
                                .expect("gemma-4: last-row reshape failed"),
                        ),
                        Err(arc_back) => {
                            *lr = Some(arc_back);
                            Arc::new(
                                api::zeros::<f32>(&[self.h_pad])
                                    .sync_on(stream)
                                    .expect("gemma-4: last-row fallback alloc failed"),
                            )
                        }
                    },
                    None => Arc::new(
                        api::zeros::<f32>(&[self.h_pad])
                            .sync_on(stream)
                            .expect("gemma-4: last-row first alloc failed"),
                    ),
                }
            };
            *self.prefill_last_row.borrow_mut() = Some(last_flat.clone());
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    last_flat.device_pointer().cu_deviceptr(),
                    hidden_dev.device_pointer().cu_deviceptr()
                        + (((seq_len - 1) * self.h_pad) as u64 * 4),
                    self.h_pad,
                    stream,
                )
                .expect("gemma-4: last-row D->D copy failed");
            }
            last_flat
        };
        let last_normed = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                last_dev,
                self.norm_weights.get("model.norm.weight").unwrap(),
                1,
                h,
                self.h_pad,
                eps,
                &mut self.final_norm_scratch.borrow_mut(),
            )
            .expect("gemma-4 GPU: final norm failed");
        let logits_dev = self.lm_head_gemm(&last_normed, 1, SLOT_LOGITS);
        self.download_logits(&logits_dev)
    }

    /// PLE GEMMs bypass the decode slot pool: their n (ple_total / ple)
    /// does not match any slot's design capacity, and the f32
    /// coalesced-into path requires an EXACTLY [n] out tensor -- a shared
    /// slot drains on every failed submit (found on the E2B decode path:
    /// per_layer_model_proj n=8960 vs SLOT_GATE 12288). m>1 never touches
    /// the slot pool (mmq/nograph or the allocating tiled GEMM).
    fn g4_gemm_ple(&self, a: &Arc<Tensor<f32>>, name: &str, m: usize) -> Arc<Tensor<f32>> {
        if m > 1 {
            return self.gemm_any_d2d_slot(a, name, m, SLOT_GATE);
        }
        // m == 1 f32: the GEMV kernels, NOT gemm_d2d's BM=64 mma -- the
        // mma runs 1 valid row in a [64, BN] tile (the documented BM=1
        // scalar-fallback class; the MLA router + dense-down GEMMs
        // measured ~240us EACH through it in the mla-fast2 nsys, 38% of
        // GPU time at 13,770 launches). The input contract matches
        // mla_gemm_in/g4_gemm_in's m=1 [1, k_pad]; non-conforming
        // inputs keep the old (slow but correct) mma path.
        if let Some(dw) = self.device_weights.get(name) {
            if a.size() == dw.k_pad {
                if dw.k_pad % 128 == 0 {
                    return self
                        .matmul
                        .forward_gemv_coalesced_d2d(a, &dw.tensor, dw.n, dw.k_pad)
                        .expect("g4_gemm_ple: f32 m=1 coalesced GEMV failed");
                }
                return self
                    .matmul
                    .forward_gemv_device_to_device(a, &dw.tensor, dw.n, dw.k_pad)
                    .expect("g4_gemm_ple: f32 m=1 GEMV failed");
            }
            return self.gemm_d2d(a, name, 1);
        }
        if self.device_weights_q4k.contains_key(name) {
            return self.gemm_q4k_d2d(a, name);
        }
        if self.device_weights_q6k.contains_key(name) {
            return self.gemm_q6k_d2d(a, name);
        }
        if self.device_weights_q2.contains_key(name) {
            return self.gemm_q2_d2d(a, name);
        }
        self.gemm_any_d2d_slot(a, name, 1, SLOT_GATE)
    }

    /// Rank-1 view of a device tensor (the elementwise kernels partition
    /// flat inputs; rmsnorm/GEMM outputs may carry a 2D runtime shape).
    fn g4_flat(t: &Arc<Tensor<f32>>) -> Arc<Tensor<f32>> {
        let n = t.size();
        if n == 0 {
            return t.clone();
        }
        t.clone()
            .reshape(&[n])
            .expect("gemma-4 GPU: flat reshape failed")
            .into()
    }

    /// Per-head RMSNorm over a flat [m * num_heads * head_dim] tensor via
    /// the fused block-rmsnorm (blocks = m*num_heads, B = head_dim).
    fn g4_head_norm(        &self,
        x: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        scratch: &RefCell<RmsnormScratch>,
    ) -> Arc<Tensor<f32>> {
        let w = self
            .norm_weights
            .get(weight_name)
            .unwrap_or_else(|| panic!("gemma-4 GPU: norm weight {weight_name} missing"));
        self.cutile_rmsnorm
            .forward_device_fused_scratch(
                self.matmul.stream(),
                Self::g4_flat(x),
                w,
                m * num_heads,
                head_dim,
                head_dim,
                eps,
                &mut scratch.borrow_mut(),
            )
            .expect("gemma-4 GPU: head norm failed")
    }

    /// Whether any quantized/f32 source holds `name` (the v_proj presence
    /// check -- see the CPU round's use_alternative_attention bug).
    fn g4_has_tensor(&self, name: &str) -> bool {
        self.device_weights.contains_key(name)
            || self.device_weights_q4k.contains_key(name)
            || self.device_weights_q6k.contains_key(name)
            || self.device_weights_q2.contains_key(name)
            || self.device_weights_mxfp4_tiled.contains_key(name)
    }

    /// Reclaim a G4 staging buffer or allocate a fresh zeroed one of `n`
    /// elements (the down_proj_pad pattern).
    fn g4_take_buf(
        &self,
        cell: &RefCell<Option<Arc<Tensor<f32>>>>,
        n: usize,
    ) -> Arc<Tensor<f32>> {
        let stream = self.matmul.stream();
        cell.borrow_mut()
            .take()
            .and_then(|arc| Arc::try_unwrap(arc).ok())
            .filter(|t| t.size() == n)
            .map(Arc::new)
            .unwrap_or_else(|| {
                Arc::new(
                    api::zeros::<f32>(&[n])
                        .sync_on(stream)
                        .expect("gemma-4 GPU: staging alloc failed"),
                )
            })
    }

    /// Row pad [m, valid] -> [m, pad] via a keyed pre-zeroed buffer (the
    /// pad_rows_device pattern, keyed (m, pad) for the per-layer widths).
    fn g4_pad_rows(
        &self,
        src: &Arc<Tensor<f32>>,
        valid_cols: usize,
        pad_cols: usize,
        m: usize,
    ) -> Arc<Tensor<f32>> {
        if pad_cols == valid_cols {
            return src.clone();
        }
        let stream = self.matmul.stream();
        let g4s = self.g4.as_ref().unwrap();
        let padded: Arc<Tensor<f32>> = {
            let mut bufs = g4s.gemv_pad_bufs.borrow_mut();
            match bufs.get(&(m, pad_cols)) {
                Some(buf) => buf.clone(),
                None => {
                    let buf = Arc::new(
                        api::zeros::<f32>(&[m * pad_cols])
                            .sync_on(stream)
                            .expect("gemma-4 GPU: pad alloc failed"),
                    );
                    bufs.insert((m, pad_cols), buf.clone());
                    buf
                }
            }
        };
        let src_base = src.device_pointer().cu_deviceptr();
        let dst_base = padded.device_pointer().cu_deviceptr();
        for r in 0..m {
            let src_p = src_base + (r * valid_cols * std::mem::size_of::<f32>()) as u64;
            let dst_p = dst_base + (r * pad_cols * std::mem::size_of::<f32>()) as u64;
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(dst_p, src_p, valid_cols, stream)
                    .expect("gemma-4 GPU: pad D->D failed");
            }
        }
        padded
    }

    /// Normalize a GEMM input for the gemma-4 loop to rank-2 [m, width]:
    /// f32 weights run at their padded k_pad (zero columns appended);
    /// quantized weights (Q4K/Q6K mmq/batch paths) want the COMPACT k
    /// (a.size() == m*k exactly) -- strided activations (e.g. the
    /// non-pow2-h [m, h_pad] rmsnorm output) are row-compacted or padded
    /// to match.  m=1: [1, next_pow2(k)] (the gemv reshape contract; the
    /// valid prefix + zero pad makes the wider read exact).
    fn g4_gemm_in(
        &self,
        t: &Arc<Tensor<f32>>,
        k: usize,
        m: usize,
        weight_name: &str,
    ) -> Arc<Tensor<f32>> {
        if m == 1 {
            let cols = next_pow2(k);
            let n = t.size();
            if n >= cols {
                return t
                    .clone()
                    .reshape(&[1, n])
                    .expect("gemma-4 GPU: gemv input reshape failed")
                    .into();
            }
            let stream = self.matmul.stream();
            let g4s = self.g4.as_ref().unwrap();
            let padded: Arc<Tensor<f32>> = {
                let mut bufs = g4s.gemv_pad_bufs.borrow_mut();
                match bufs.get(&(1, cols)) {
                    Some(buf) => buf.clone(),
                    None => {
                        let buf = Arc::new(
                            api::zeros::<f32>(&[1, cols])
                                .sync_on(stream)
                                .expect("gemma-4 GPU: gemv pad alloc failed"),
                        );
                        bufs.insert((1, cols), buf.clone());
                        buf
                    }
                }
            };
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    padded.device_pointer().cu_deviceptr(),
                    t.device_pointer().cu_deviceptr(),
                    n,
                    stream,
                )
                .expect("gemma-4 GPU: gemv pad D->D failed");
            }
            return padded;
        }
        // m > 1: target row width.
        let width = match self.device_weights.get(weight_name) {
            Some(dw) => dw.k_pad,
            None => k,
        };
        let cur = t.size() / m;
        if cur == width {
            return t
                .clone()
                .reshape(&[m, width])
                .expect("gemma-4 GPU: gemm input reshape failed")
                .into();
        }
        // Row-wise copy (compact when cur > width, zero-pad when cur <
        // width) into a keyed [m, width] buffer.
        let stream = self.matmul.stream();
        let g4s = self.g4.as_ref().unwrap();
        let dst: Arc<Tensor<f32>> = {
            let mut bufs = g4s.gemv_pad_bufs.borrow_mut();
            match bufs.get(&(m, width)) {
                Some(buf) => buf.clone(),
                None => {
                    let buf = Arc::new(
                        api::zeros::<f32>(&[m, width])
                            .sync_on(stream)
                            .expect("gemma-4 GPU: gemm row-copy alloc failed"),
                    );
                    bufs.insert((m, width), buf.clone());
                    buf
                }
            }
        };
        let copy_cols = cur.min(width);
        let src_base = t.device_pointer().cu_deviceptr();
        let dst_base = dst.device_pointer().cu_deviceptr();
        for r in 0..m {
            let src_p = src_base + (r * cur * std::mem::size_of::<f32>()) as u64;
            let dst_p = dst_base + (r * width * std::mem::size_of::<f32>()) as u64;
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(dst_p, src_p, copy_cols, stream)
                    .expect("gemma-4 GPU: gemm row-copy D->D failed");
            }
        }
        dst
    }

    /// Reclaim an MLA staging buffer or allocate a fresh zeroed one of `n`
    /// elements (the g4_take_buf pattern, over MlaGpuState).
    fn mla_take_buf(
        &self,
        cell: &RefCell<Option<Arc<Tensor<f32>>>>,
        n: usize,
    ) -> Arc<Tensor<f32>> {
        let stream = self.matmul.stream();
        cell.borrow_mut()
            .take()
            .and_then(|arc| Arc::try_unwrap(arc).ok())
            .filter(|t| t.size() == n)
            .map(Arc::new)
            .unwrap_or_else(|| {
                Arc::new(
                    api::zeros::<f32>(&[n])
                        .sync_on(stream)
                        .expect("MLA GPU: staging alloc failed"),
                )
            })
    }

    /// Row pad [m, valid] -> [m, pad] via a keyed pre-zeroed buffer (the
    /// g4_pad_rows pattern over MlaGpuState; used for the Q6K-padded
    /// expert down-projection activations and h_pad row pads).
    fn mla_pad_rows(
        &self,
        src: &Arc<Tensor<f32>>,
        valid_cols: usize,
        pad_cols: usize,
        m: usize,
    ) -> Arc<Tensor<f32>> {
        if pad_cols == valid_cols {
            return src.clone();
        }
        let stream = self.matmul.stream();
        let ms = self.mla.as_ref().unwrap();
        let padded: Arc<Tensor<f32>> = {
            let mut bufs = ms.gemv_pad_bufs.borrow_mut();
            // Bounded: the (m, width) key grows one entry per distinct
            // per-expert row count; evict the whole (Arc-valued) map when
            // it outgrows the cap -- live tensors survive via their Arcs.
            if bufs.len() > 32 {
                bufs.clear();
            }
                        match bufs.get(&(m, pad_cols)) {
                Some(buf) => buf.clone(),
                None => {
                    let buf = Arc::new(
                        api::zeros::<f32>(&[m * pad_cols])
                            .sync_on(stream)
                            .expect("MLA GPU: pad alloc failed"),
                    );
                    bufs.insert((m, pad_cols), buf.clone());
                    buf
                }
            }
        };
        let src_base = src.device_pointer().cu_deviceptr();
        let dst_base = padded.device_pointer().cu_deviceptr();
        for r in 0..m {
            let src_p = src_base + (r * valid_cols * std::mem::size_of::<f32>()) as u64;
            let dst_p = dst_base + (r * pad_cols * std::mem::size_of::<f32>()) as u64;
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(dst_p, src_p, valid_cols, stream)
                    .expect("MLA GPU: pad D->D failed");
            }
        }
        padded
    }

    /// Normalize a GEMM input for the MLA loop (the g4_gemm_in contract
    /// over MlaGpuState): f32 weights run at k_pad, quantized at the
    /// compact k; m=1 -> [1, next_pow2(k)].
    fn mla_gemm_in(
        &self,
        t: &Arc<Tensor<f32>>,
        cur: usize,
        k: usize,
        m: usize,
        weight_name: &str,
    ) -> Arc<Tensor<f32>> {
        if m == 1 {
            // f32 weights run the coalesced GEMV at their stored k_pad;
            // quantized weights derive k from their block count (the
            // passed k is the weight's element count -- e_inter_q6k for
            // the re-encoded Q6K downs).
            let cols = match self.device_weights.get(weight_name) {
                Some(dw) => dw.k_pad,
                None => next_pow2(k),
            };
            let n = t.size();
            if n == cols {
                return t
                    .clone()
                    .reshape(&[1, n])
                    .expect("MLA GPU: gemv input reshape failed")
                    .into();
            }
            // n != cols: compact (silu pads its output up to SILU_B) or
            // zero-pad into the keyed [1, cols] buffer -- the coalesced
            // GEMV requires x to be EXACTLY [1, k_pad].
            let stream = self.matmul.stream();
            let ms = self.mla.as_ref().unwrap();
            let padded: Arc<Tensor<f32>> = {
                let mut bufs = ms.gemv_pad_bufs.borrow_mut();
            // Bounded: the (m, width) key grows one entry per distinct
            // per-expert row count; evict the whole (Arc-valued) map when
            // it outgrows the cap -- live tensors survive via their Arcs.
            if bufs.len() > 32 {
                bufs.clear();
            }
                            match bufs.get(&(1, cols)) {
                    Some(buf) => buf.clone(),
                    None => {
                        let buf = Arc::new(
                            api::zeros::<f32>(&[1, cols])
                                .sync_on(stream)
                                .expect("MLA GPU: gemv pad alloc failed"),
                        );
                        bufs.insert((1, cols), buf.clone());
                        buf
                    }
                }
            };
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    padded.device_pointer().cu_deviceptr(),
                    t.device_pointer().cu_deviceptr(),
                    n.min(cols),
                    stream,
                )
                .expect("MLA GPU: gemv pad D->D failed");
            }
            return padded;
        }
        let width = match self.device_weights.get(weight_name) {
            Some(dw) => dw.k_pad,
            None => k,
        };
        // `cur` is the CALLER-supplied true row width: inferring it from
        // t.size()/m breaks on flat-padded tensors (the SiLU output pads
        // n up to a 256 multiple with a TAIL, making size/m = 1411 for a
        // 1408-wide 37-row activation -- every row past 0 shifted).
        if cur == width {
            return t
                .clone()
                .reshape(&[m, width])
                .expect("MLA GPU: gemm input reshape failed")
                .into();
        }
        // Row-wise copy (compact when cur > width, zero-pad when cur <
        // width) into a keyed [m, width] buffer (the g4_gemm_in tail).
        let stream = self.matmul.stream();
        let ms = self.mla.as_ref().unwrap();
        let dst: Arc<Tensor<f32>> = {
            let mut bufs = ms.gemv_pad_bufs.borrow_mut();
            // Bounded: the (m, width) key grows one entry per distinct
            // per-expert row count; evict the whole (Arc-valued) map when
            // it outgrows the cap -- live tensors survive via their Arcs.
            if bufs.len() > 32 {
                bufs.clear();
            }
                        match bufs.get(&(m, width)) {
                Some(buf) => buf.clone(),
                None => {
                    // rank-2 [m, width]: the tiled GEMM requires a rank-2 x
                    let buf = Arc::new(
                        api::zeros::<f32>(&[m, width])
                            .sync_on(stream)
                            .expect("MLA GPU: gemm row-copy alloc failed"),
                    );
                    bufs.insert((m, width), buf.clone());
                    buf
                }
            }
        };
        let copy_cols = cur.min(width);
        let src_base = t.device_pointer().cu_deviceptr();
        let dst_base = dst.device_pointer().cu_deviceptr();
        for r in 0..m {
            let src_p = src_base + (r * cur * std::mem::size_of::<f32>()) as u64;
            let dst_p = dst_base + (r * width * std::mem::size_of::<f32>()) as u64;
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(dst_p, src_p, copy_cols, stream)
                    .expect("MLA GPU: gemm row-copy D->D failed");
            }
        }
        dst
    }

    /// MLA GEMM dispatch: m>1 through the standard slot path, m=1 around
    /// the decode slot pool (the g4_gemm_ple route -- the per-head absorb
    /// GEMMs have n/k that match no slot's design capacity and would
    /// drain it every call).  The m>1 Q4K prefill-batch path returns a
    /// SLOT-POOLED output buffer (reused across every GEMM routed through
    /// the same slot -- the standard layer loop gives each projection its
    /// OWN slot; the MLA path has far more weights than slots), so the
    /// result is COPIED into a private exact-size buffer before return --
    /// holding the raw pooled tensor across the next GEMM would alias
    /// (found on V2-Lite: kv_a's 2x576 write clobbered t0 heads 0-5 of
    /// the still-live q_full).
    fn mla_gemm(
        &self,
        a: &Arc<Tensor<f32>>,
        name: &str,
        m: usize,
        n_out: usize,
    ) -> Arc<Tensor<f32>> {
        let out = self.g4_gemm_ple(a, name, m);
        let want = m * n_out;
        if out.size() < want {
            panic!("MLA GPU: GEMM {name} produced {} elements, need {want}", out.size());
        }
        let stream = self.matmul.stream();
        let ms = self.mla.as_ref().unwrap();
        let key = name.to_string();
        let dst: Arc<Tensor<f32>> = {
            let mut bufs = ms.mla_out_bufs.borrow_mut();
            let need = match bufs.get(&key) {
                Some(buf) => buf.size() < want,
                None => true,
            };
            if need {
                // Grow-only: replaces the undersized backing buffer; the
                // old one frees when its last view clone drops (the
                // stream-ordered copy below never touches it).
                let buf: Arc<Tensor<f32>> = Arc::new(
                    api::zeros::<f32>(&[want])
                        .sync_on(stream)
                        .expect("MLA GPU: gemm out alloc failed"),
                );
                bufs.insert(key, buf.clone());
                buf
            } else {
                bufs.get(&key).unwrap().clone()
            }
        };
        unsafe {
            cuda_core::memcpy_dtod_async::<f32>(
                dst.device_pointer().cu_deviceptr(),
                out.device_pointer().cu_deviceptr(),
                want,
                stream,
            )
            .expect("MLA GPU: gemm out D->D failed");
        }
        Self::mla_view(&dst, want)
    }

    /// Exact-size [n] alias view of the first `n` elements of `buf` (the
    /// grow-only pool's backing buffer may be larger; consumers read
    /// exactly `n`).  Rank-1, matching the fresh-alloc shape the callers
    /// were written against.
    fn mla_view(buf: &Arc<Tensor<f32>>, n: usize) -> Arc<Tensor<f32>> {
        // SAFETY: read/alias view of a pool backing buffer that outlives
        // every view (held by the same MlaGpuState map); 4-byte aligned.
        unsafe {
            Tensor::<f32>::borrow_raw_parts(
                buf.device_pointer().cu_deviceptr(),
                buf.context().clone(),
                vec![n as i32],
                vec![1],
            )
        }
        .into()
    }

    /// [`Self::mla_gemm`] into a CALLER-PROVIDED rotation cell (the
    /// per-expert prefill loop: two grow-only cells serve every expert's
    /// gate/up/down -- the per-name pool would hold ~5k expert buffers).
    /// `cell` 0 = gate, 1 = up; the down reuses cell 0 (gate is dead
    /// after the SiLU).
    fn mla_gemm_cell(
        &self,
        a: &Arc<Tensor<f32>>,
        name: &str,
        m: usize,
        n_out: usize,
        cell: usize,
    ) -> Arc<Tensor<f32>> {
        let out = self.g4_gemm_ple(a, name, m);
        let want = m * n_out;
        if out.size() < want {
            panic!("MLA GPU: GEMM {name} produced {} elements, need {want}", out.size());
        }
        let stream = self.matmul.stream();
        let ms = self.mla.as_ref().unwrap();
        let dst: Arc<Tensor<f32>> = {
            let mut cells = ms.moe_expert_bufs.borrow_mut();
            let need = match &cells[cell] {
                Some(buf) => buf.size() < want,
                None => true,
            };
            if need {
                let buf: Arc<Tensor<f32>> = Arc::new(
                    api::zeros::<f32>(&[want])
                        .sync_on(stream)
                        .expect("MLA GPU: gemm cell alloc failed"),
                );
                cells[cell] = Some(buf.clone());
                buf
            } else {
                cells[cell].as_ref().unwrap().clone()
            }
        };
        unsafe {
            cuda_core::memcpy_dtod_async::<f32>(
                dst.device_pointer().cu_deviceptr(),
                out.device_pointer().cu_deviceptr(),
                want,
                stream,
            )
            .expect("MLA GPU: gemm cell D->D failed");
        }
        Self::mla_view(&dst, want)
    }

    /// Zero `n` f32 elements of a device buffer (cudaMemsetD32Async).
    fn mla_zero(&self, t: &Arc<Tensor<f32>>, n: usize) {
        let stream = self.matmul.stream();
        unsafe {
            cuda_core::sys::cuMemsetD32Async(
                t.device_pointer().cu_deviceptr(),
                0,
                n,
                stream.cu_stream(),
            );
        }
    }

    /// Rank-1 view (the g4_flat contract).
    fn mla_flat(t: &Arc<Tensor<f32>>) -> Arc<Tensor<f32>> {
        let n = t.size();
        if n == 0 {
            return t.clone();
        }
        t.clone()
            .reshape(&[n])
            .expect("MLA GPU: flat reshape failed")
            .into()
    }

    /// DeepSeek MLA forward (GPU): the CPU-validated absorbed semantics
    /// (engine mla.rs / model.rs forward_quantized MLA branch) on the
    /// existing GPU machinery -- per-layer GEMMs through `mla_gemm`
    /// (Q4K/Q6K/f32), the latent RMSNorm + YaRN-mscale Norm-mode rope via
    /// the custom-table rope path, MQA-shaped paged flash attention over
    /// the latent rows, the per-head k_b absorb / v_b up-projection as
    /// small GEMMs, and the deepseek MoE (host routing, per-expert
    /// gathered GEMMs, race-free scatter-accumulate).
    ///
    /// KV layout: ONE latent row per token [c_kv || k_pe], zero-padded up
    /// to the pow2 pool width (576 -> 1024 on V2-Lite; the padded tail
    /// contributes exact zeros to every dot product). V is the latent
    /// PREFIX of the K row -- v1 writes V := K (a duplicate the attention
    /// reads only through kv_lora); a K-only pool with V views is the
    /// recorded follow-up. Attention scale is `mla_kq_scale` (the YaRN
    /// mscale^2 / sqrt(q_head_dim) chain).
    ///
    /// v1 scope: eager (no CUDA graphs, no oxide decode-attn, no batch
    /// fast paths), the f32 KV pool, single-sequence; batch decode runs
    /// per-row through `forward` (composition-invariant by construction).
    /// The MoE router logits are downloaded for host routing (one sync
    /// per MoE layer) and the expert down-projections run through the
    /// Q6K re-encode (see upload_q6k_requant_padded).
    fn forward_mla(
        &self,
        position: usize,
        token_ids: &[u32],
        qweights: &QuantizedWeights,
        gpu_kv_cache: &mut CutileKvCache,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let mlax = cfg.mla.as_ref().expect("forward_mla: config.mla missing");
        let ms = self.mla.as_ref().expect("forward_mla: mla state missing");
        let h = cfg.hidden_size;
        let h_pad = self.h_pad;
        let n_heads = cfg.num_attention_heads;
        let seq_len = token_ids.len();
        let eps = cfg.layer_norm_eps;
        let kv_lora = mlax.kv_lora_rank;
        let rope_d = mlax.qk_rope_head_dim;
        let nope_d = mlax.qk_nope_head_dim;
        let v_head_d = mlax.v_head_dim;
        let q_head_d = mlax.q_head_dim;
        let cache_d = mlax.cache_dim();
        let pool_d = ms.kv_dim_pool;
        let c = ms.c_tile;
        let q_dim_m = n_heads * q_head_d;
        let vo_dim = n_heads * v_head_d;
        let stream = self.matmul.stream();

        assert!(
            gpu_kv_cache.kv_f32(),
            "MLA GPU path requires the f32 KV pool (TEMPURA_KV_DTYPE unset)"
        );
        if position == 0 {
            gpu_kv_cache.reset();
        }
        if !gpu_kv_cache.can_append_device(seq_len) {
            panic!(
                "MLA GPU: KV pool cannot hold {seq_len} more tokens \
                 (cap {}); raise TEMPURA_KV_POOL_TOKENS",
                gpu_kv_cache.gpu_capacity_tokens()
            );
        }

        // --- embedding (host lookup; deepseek has no embedding scale) ------
        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            qweights.embed_token(tok, h, &mut hidden[t * h..(t + 1) * h]);
        }
        let mut hidden_dev = self.to_device_flat_padded(&hidden, seq_len, h, h_pad);

        let positions: Vec<u32> = (position..position + seq_len)
            .map(|p| p as u32)
            .collect();
        // The exact llama.cpp YaRN tables (mscale chain, corr dims) --
        // applied on the host by MlaRope::apply (the CPU reference).
        let rope_tab = crate::mla::MlaRope::new(cfg, mlax);
        let attn_scale = crate::mla::mla_kq_scale(cfg, mlax);
        let mla_trace = std::env::var("TEMPURA_MLA_TRACE").is_ok();

        let ds = cfg.deepseek_moe;
        let e_inter = ds.map(|d| d.expert_intermediate_size).unwrap_or(0);
        let e_inter_q6k = e_inter.div_ceil(Q6K_QK) * Q6K_QK;
        let s_inter = ds.map(|d| d.n_shared_experts * d.expert_intermediate_size).unwrap_or(0);

        let silu = |gate: &Arc<Tensor<f32>>,
                    up: &Arc<Tensor<f32>>,
                    m: usize,
                    width: usize|
         -> Arc<Tensor<f32>> {
            let mut bufs = ms.silu_bufs.borrow_mut();
                // Bounded (the 2026-12-01d OOM fix): the size-only key grows
                // one entry per distinct expert row count -- evict the whole
                // (Arc-valued) map at the cap; live tensors survive via Arcs.
                if bufs.len() > 24 {
                    bufs.clear();
                }
                            let e = bufs.entry(m * width).or_insert(None);
            let out = self
                .cutile_elementwise
                .silu_mul_device_scratch(gate, up, m, width, e, stream)
                .expect("MLA GPU: SiLU-gate failed");
            *e = Some(out.clone());
            out
        };
        let add = |a: &Arc<Tensor<f32>>,
                   b: &Arc<Tensor<f32>>,
                   n: usize|
         -> Arc<Tensor<f32>> {
            let mut bufs = ms.add_bufs.borrow_mut();
            let e = bufs.entry(n).or_insert(None);
            self.add_device_scratch(a, b, n, e)
        };
        let rmsnorm = |x: Arc<Tensor<f32>>,
                       w_name: &str,
                       rows: usize,
                       width: usize,
                       scratch: &RefCell<RmsnormScratch>|
         -> Arc<Tensor<f32>> {
            let w = self
                .norm_weights
                .get(w_name)
                .unwrap_or_else(|| panic!("MLA GPU: norm weight {w_name} missing"));
            self.cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    Self::mla_flat(&x),
                    w,
                    rows,
                    width,
                    width,
                    eps,
                    &mut scratch.borrow_mut(),
                )
                .expect("MLA GPU: rmsnorm failed")
        };

        for layer in 0..cfg.num_layers {
            let p = format!("model.layers.{layer}");

            // -- pre-attention norm -----------------------------------------
            let normed = rmsnorm(
                hidden_dev.clone(),
                &format!("{p}.input_layernorm.weight"),
                seq_len,
                h,
                &self.prefill_pre_attn_norm_scratch,
            );
            // rmsnorm output rows are h_pad wide (the scratch contract) --
            // compact to h for the quantized GEMM inputs below.
            let normed_h = self.mla_pad_rows(&normed, h_pad, h, seq_len);

            // -- q (lite: direct; q_lora: q_a -> norm -> q_b) ----------------
            let q_full = if mlax.q_lora_rank > 0 {
                let qa = self.mla_gemm(
                    &self.mla_gemm_in(&normed_h, h, h, seq_len, &format!("{p}.self_attn.q_a_proj.weight")),
                    &format!("{p}.self_attn.q_a_proj.weight"),
                    seq_len,
                    mlax.q_lora_rank,
                );
                let qa_n = rmsnorm(
                    qa,
                    &format!("{p}.self_attn.q_a_layernorm.weight"),
                    seq_len,
                    mlax.q_lora_rank,
                    &ms.qa_norm,
                );
                self.mla_gemm(
                    &self.mla_gemm_in(&qa_n, mlax.q_lora_rank, mlax.q_lora_rank, seq_len, &format!("{p}.self_attn.q_b_proj.weight")),
                    &format!("{p}.self_attn.q_b_proj.weight"),
                    seq_len,
                    q_dim_m,
                )
            } else {
                self.mla_gemm(
                    &self.mla_gemm_in(&normed_h, h, h, seq_len, &format!("{p}.self_attn.q_proj.weight")),
                    &format!("{p}.self_attn.q_proj.weight"),
                    seq_len,
                    q_dim_m,
                )
            };
            let q_full = Self::mla_flat(&q_full); // [seq, n_heads, q_head_d]

            // -- kv_a: latent + k_pe, latent normed, k_pe roped -------------
            let kv_a = self.mla_gemm(
                &self.mla_gemm_in(&normed_h, h, h, seq_len, &format!("{p}.self_attn.kv_a_proj_with_mqa.weight")),
                &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                seq_len,
                cache_d,
            );
            let kv_a = Self::mla_flat(&kv_a); // [seq, cache_d]
            let latent = {
                let buf = self.mla_take_buf(&ms.q_abs_buf, seq_len * kv_lora);
                let buf = tempura_kernels::cutile_elementwise::gather_off_dev(
                    &kv_a, buf, seq_len, cache_d, 0, kv_lora, c, stream,
                )
                .expect("MLA GPU: latent gather failed");
                *ms.q_abs_buf.borrow_mut() = Some(buf.clone());
                buf
            };
            let k_pe = {
                let buf = self.mla_take_buf(&ms.q_pe_buf, seq_len * rope_d);
                let buf = tempura_kernels::cutile_elementwise::gather_off_dev(
                    &kv_a, buf, seq_len, cache_d, kv_lora, rope_d, c, stream,
                )
                .expect("MLA GPU: k_pe gather failed");
                *ms.q_pe_buf.borrow_mut() = Some(buf.clone());
                buf
            };
            let latent_n = rmsnorm(
                latent,
                &format!("{p}.self_attn.kv_a_layernorm.weight"),
                seq_len,
                kv_lora,
                &ms.latent_norm,
            );
            if std::env::var("TEMPURA_MLA_DUMP").is_ok() && layer == 0 {
                let kp = self.download_device_tensor(&Self::mla_flat(&k_pe));
                std::fs::write(
                    "/tmp/mla-dump-k_pe_pre.gpu.bin",
                    kp.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                )
                .unwrap();
            }
            // Norm-mode rope ON THE DEVICE (cutile_rope_norm): adjacent-
            // pair rotation over the compact rope portions with caller-
            // supplied cos/sin tables -- the exact MlaRope::cos_sin values
            // (the YaRN mscale chain cannot be expressed as (theta,
            // attn_factor)), uploaded ONCE per forward and shared by all
            // layers. The kernel arithmetic is op-for-op the host
            // reference, so the output is BIT-IDENTICAL to MlaRope::apply
            // (which stays as the TEMPURA_NO_MLA_DEV_ROPE=1 bisect path).
            let dev_rope = std::env::var("TEMPURA_NO_MLA_DEV_ROPE").as_deref() != Ok("1");
            {
                let key_match = ms.rope_pos_key.borrow().as_slice() == positions.as_slice();
                if dev_rope && !key_match {
                    let half = rope_d / 2;
                    let mut cos_v = vec![0.0f32; seq_len * half];
                    let mut sin_v = vec![0.0f32; seq_len * half];
                    for (t, &pos) in positions.iter().enumerate() {
                        let (c, s) = rope_tab.cos_sin(pos);
                        cos_v[t * half..(t + 1) * half].copy_from_slice(&c);
                        sin_v[t * half..(t + 1) * half].copy_from_slice(&s);
                    }
                    let up = |v: Vec<f32>| -> Arc<Tensor<f32>> {
                        api::copy_host_vec_to_device(&Arc::new(v))
                            .sync_on(stream)
                            .expect("MLA GPU: rope table upload failed")
                            .into()
                    };
                    ms.rope_cos.replace(Some(up(cos_v)));
                    ms.rope_sin.replace(Some(up(sin_v)));
                    *ms.rope_pos_key.borrow_mut() = positions.clone();
                }
            }
            let rope_host = |dev: &Arc<Tensor<f32>>, heads: usize| -> Arc<Tensor<f32>> {
                let mut h = self.download_device_tensor(dev);
                rope_tab.apply(&mut h, heads, rope_d, 0, &positions);
                let out: Arc<Tensor<f32>> =
                    api::copy_host_vec_to_device(&Arc::new(h))
                        .sync_on(stream)
                        .expect("MLA GPU: rope upload failed")
                        .into();
                out
            };
            let rope_dev = |dev: &Arc<Tensor<f32>>,
                            heads: usize,
                            z: &RefCell<Option<Arc<Tensor<f32>>>>|
             -> Arc<Tensor<f32>> {
                let n = seq_len * heads * rope_d;
                let z = self.mla_take_buf(z, n);
                let out = tempura_kernels::cutile_elementwise::rope_norm_dev(
                    dev,
                    z,
                    ms.rope_cos.borrow().as_ref().unwrap(),
                    ms.rope_sin.borrow().as_ref().unwrap(),
                    seq_len * heads,
                    rope_d,
                    heads,
                    stream,
                )
                .expect("MLA GPU: device rope failed");
                out
            };
            let apply_rope = |dev: &Arc<Tensor<f32>>,
                              heads: usize,
                              z: &RefCell<Option<Arc<Tensor<f32>>>>|
             -> Arc<Tensor<f32>> {
                let out = if dev_rope {
                    rope_dev(dev, heads, z)
                } else {
                    rope_host(dev, heads)
                };
                if dev_rope {
                    *z.borrow_mut() = Some(out.clone());
                }
                out
            };
            let k_pe_rot = apply_rope(&Self::mla_flat(&k_pe), 1, &ms.rope_z_k);

            // -- assemble the padded latent K row [seq, pool_d] --------------
            // (V := K: the attention reads V only through the first
            // kv_lora columns, which are the latent prefix of K.)
            let k_pad = self.mla_take_buf(&ms.k_pad_buf, seq_len * pool_d);
            self.mla_zero(&k_pad, seq_len * pool_d);
            let k_pad = tempura_kernels::cutile_elementwise::scatter_off_dev(
                &Self::mla_flat(&latent_n),
                k_pad,
                seq_len,
                pool_d,
                0,
                kv_lora,
                c,
                stream,
            )
            .expect("MLA GPU: latent scatter failed");
            let k_pad = tempura_kernels::cutile_elementwise::scatter_off_dev(
                &Self::mla_flat(&k_pe_rot),
                k_pad,
                seq_len,
                pool_d,
                kv_lora,
                rope_d,
                c,
                stream,
            )
            .expect("MLA GPU: k_pe scatter failed");
            *ms.k_pad_buf.borrow_mut() = Some(k_pad.clone());
            if std::env::var("TEMPURA_MLA_DUMP").is_ok() && layer == 0 {
                let kp = self.download_device_tensor(&Self::mla_flat(&k_pe_rot));
                std::fs::write(
                    "/tmp/mla-dump-k_pe_post.gpu.bin",
                    kp.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                )
                .unwrap();
            }

            // -- q rope over the per-head rope portions ----------------------
            let q_pe = {
                let buf = self.mla_take_buf(&ms.q_nope_buf, seq_len * n_heads * rope_d);
                let buf = tempura_kernels::cutile_elementwise::gather_off_dev(
                    &q_full,
                    buf,
                    seq_len * n_heads,
                    q_head_d,
                    nope_d,
                    rope_d,
                    c,
                    stream,
                )
                .expect("MLA GPU: q_pe gather failed");
                *ms.q_nope_buf.borrow_mut() = Some(buf.clone());
                buf
            };
            let q_pe_rot = apply_rope(&Self::mla_flat(&q_pe), n_heads, &ms.rope_z_q);

            // -- absorb: batched (ONE launch for all heads) or per-head -----
            // The batched arm (default) replaces 2*n_heads GEMMs +
            // 4*n_heads gather/scatters per layer with ONE
            // cutile_mla_absorb launch writing the compact
            // [seq*n_heads, kv_lora] q_lat; TEMPURA_NO_MLA_BATCH=1
            // bisects back to the per-head chain.
            let kb_name = format!("{p}.self_attn.k_b_proj.weight");
            let vb_name = format!("{p}.self_attn.v_b_proj.weight");
            let batched = std::env::var("TEMPURA_NO_MLA_BATCH").as_deref() != Ok("1")
                && ms.kb_blobs.borrow().contains_key(&kb_name)
                && ms.vb_blobs.borrow().contains_key(&vb_name);
            let q_lat: Option<Arc<Tensor<f32>>> = if batched {
                let kb_blob = ms.kb_blobs.borrow().get(&kb_name).cloned().unwrap();
                let buf = self.mla_take_buf(&ms.q_lat_buf, seq_len * n_heads * kv_lora);
                let out = tempura_kernels::cutile_mla::mla_absorb_dev(
                    &q_full,
                    &kb_blob,
                    buf,
                    seq_len,
                    n_heads,
                    q_head_d,
                    nope_d,
                    kv_lora,
                    stream,
                )
                .expect("MLA GPU: batched absorb failed");
                *ms.q_lat_buf.borrow_mut() = Some(out.clone());
                if mla_trace && layer == 0 {
                    self.nan_report("mla L0 q_lat", &out);
                }
                Some(out)
            } else {
                None
            };
            let mut q_attn = self.mla_take_buf(&ms.q_attn_buf, seq_len * n_heads * pool_d);
            if !batched {
                self.mla_zero(&q_attn, seq_len * n_heads * pool_d);
            }
            // (zero iterations on the batched arm -- q_attn unused there)
            for hd in (0..n_heads).filter(|_| !batched) {
                // q_nope for head hd: [seq, nope_d] strided out of q_full.
                let q_nope = {
                    let buf = self.mla_take_buf(&ms.lat_buf, seq_len * nope_d);
                    let buf = tempura_kernels::cutile_elementwise::gather_off_dev(
                        &q_full,
                        buf,
                        seq_len,
                        q_dim_m,
                        hd * q_head_d,
                        nope_d,
                        c,
                        stream,
                    )
                    .expect("MLA GPU: q_nope gather failed");
                    *ms.lat_buf.borrow_mut() = Some(buf.clone());
                    buf
                };
                let kb_h = format!("{kb_name}.h{hd}");
                let abs = self.mla_gemm(
                    &self.mla_gemm_in(&q_nope, nope_d, nope_d, seq_len, &kb_h),
                    &kb_h,
                    seq_len,
                    kv_lora,
                );
                if mla_trace && layer == 0 {
                    self.nan_report(&format!("mla L0 abs head{hd}"), &Self::mla_flat(&abs));
                }
                // q_attn row = token; the head's block sits at column
                // hd*pool_d of the [seq, n_heads*pool_d] tensor.
                q_attn = tempura_kernels::cutile_elementwise::scatter_off_dev(
                    &Self::mla_flat(&abs),
                    q_attn,
                    seq_len,
                    n_heads * pool_d,
                    hd * pool_d,
                    kv_lora,
                    c,
                    stream,
                )
                .expect("MLA GPU: absorbed q scatter failed");
                // roped q_pe for head hd: [seq, rope_d] strided out of
                // q_pe_rot.
                let qpe_h = {
                    let buf = self.mla_take_buf(&ms.q_pe_buf, seq_len * rope_d);
                    let buf = tempura_kernels::cutile_elementwise::gather_off_dev(
                        &Self::mla_flat(&q_pe_rot),
                        buf,
                        seq_len,
                        n_heads * rope_d,
                        hd * rope_d,
                        rope_d,
                        c,
                        stream,
                    )
                    .expect("MLA GPU: qpe_h gather failed");
                    *ms.q_pe_buf.borrow_mut() = Some(buf.clone());
                    buf
                };
                q_attn = tempura_kernels::cutile_elementwise::scatter_off_dev(
                    &qpe_h,
                    q_attn,
                    seq_len,
                    n_heads * pool_d,
                    hd * pool_d + kv_lora,
                    rope_d,
                    c,
                    stream,
                )
                .expect("MLA GPU: q_pe scatter failed");
            }
            *ms.q_attn_buf.borrow_mut() = Some(q_attn.clone());
            let q_attn = q_attn.clone();
            if std::env::var("TEMPURA_MLA_DUMP").is_ok() && layer == 0 {
                let dump = |name: &str, d: &[f32]| {
                    std::fs::write(
                        format!("/tmp/mla-dump-{name}.gpu.bin"),
                        d.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                    )
                    .unwrap();
                };
                let q_full_h = self.download_device_tensor(&q_full);
                dump("q_full", &q_full_h);
                let normed_h_d = self.download_device_tensor(&Self::mla_flat(&normed));
                let mut normed_c = vec![0.0f32; seq_len * h];
                for t in 0..seq_len {
                    normed_c[t * h..(t + 1) * h]
                        .copy_from_slice(&normed_h_d[t * h_pad..t * h_pad + h]);
                }
                dump("normed0", &normed_c);
                let hidden_h = self.download_device_tensor(&Self::mla_flat(&hidden_dev));
                let mut hidden_c = vec![0.0f32; seq_len * h];
                for t in 0..seq_len {
                    hidden_c[t * h..(t + 1) * h]
                        .copy_from_slice(&hidden_h[t * h_pad..t * h_pad + h]);
                }
                dump("hidden0", &hidden_c);
                let k_pad_h = self.download_device_tensor(&Self::mla_flat(&k_pad));
                // compact [seq, cache_d] out of the padded pool row
                let mut k_rows = vec![0.0f32; seq_len * cache_d];
                for t in 0..seq_len {
                    k_rows[t * cache_d..(t + 1) * cache_d]
                        .copy_from_slice(&k_pad_h[t * pool_d..t * pool_d + cache_d]);
                }
                dump("k_rows", &k_rows);
                let q_abs: Vec<f32> = if batched {
                    // q_lat is already the compact [seq*nh, kv_lora] form.
                    self.download_device_tensor(q_lat.as_ref().unwrap())
                } else {
                    let q_attn_h = self.download_device_tensor(&Self::mla_flat(&q_attn));
                    let mut q = vec![0.0f32; seq_len * n_heads * cache_d];
                    for t in 0..seq_len {
                        for hd in 0..n_heads {
                            let src = (t * n_heads + hd) * pool_d;
                            let dst = (t * n_heads + hd) * cache_d;
                            q[dst..dst + cache_d]
                                .copy_from_slice(&q_attn_h[src..src + cache_d]);
                        }
                    }
                    q
                };
                dump("q_abs", &q_abs);
                eprintln!("[MLA GPU DUMP] layer 0 written to /tmp/mla-dump-*.gpu.bin");
            }
            if mla_trace && layer < 2 {
                self.nan_report(&format!("mla L{layer} q_attn"), &q_attn);
                self.nan_report(&format!("mla L{layer} k_pad"), &k_pad);
                self.nan_report(&format!("mla L{layer} latent_n"), &Self::mla_flat(&latent_n));
                self.nan_report(&format!("mla L{layer} q_full"), &q_full);
            }

            // -- append the latent rows (K and V) and attend ------------------
            gpu_kv_cache
                .append_device_gpu_only(layer, &k_pad, &k_pad, seq_len)
                .expect("MLA GPU: KV append failed");
            let kv_len = gpu_kv_cache.seq_len() + seq_len;
            let (views, block_table, kv_len_dev) = gpu_kv_cache
                .paged_attn_inputs(layer, pool_d, kv_len)
                .expect("MLA GPU: paged_attn_inputs failed");
            let attn_flat = match views {
                crate::cutile_kv_cache::PagedAttnViews::F32(k_pool, v_pool) => {
                    if batched {
                        // The split-width FA: QK = q_lat.k_lat + q_rope.k_rope
                        // (partials summed pre-softmax), V and output at
                        // kv_lora width -- the 576->1024 zero padding is
                        // never read. q_pe_rot IS the q_rope tensor
                        // ([seq*n_heads, rope_d] flat).
                        //
                        // DECODE (seq_len <= BR, one q tile) routes through
                        // the SPLIT-KV variant (flash-decoding): the fused
                        // kernel's m=1 launch ran n_heads CTAs on 170 SMs --
                        // grid-starved, 57% of GPU time at 280 us avg (nsys
                        // 2026-12-01c). Splits multiply the grid; the
                        // partial buffers are size-stable (seq_pad is
                        // constant on this arm). TEMPURA_MLA_FA_SPLITS
                        // overrides the auto count; =1 bisects back to the
                        // fused kernel bit-identically.
                        let fa_br = tempura_kernels::cutile_mla::MLA_FA_BR;
                        let auto_splits = (tempura_kernels::cutile_mla::MLA_FA_DEC_CTA_TARGET
                            / n_heads)
                            .clamp(1, 32);
                        let splits: usize = if seq_len <= fa_br {
                            std::env::var("TEMPURA_MLA_FA_SPLITS")
                                .ok()
                                .and_then(|v| v.parse().ok())
                                .filter(|&s| s >= 1)
                                .unwrap_or(auto_splits)
                        } else {
                            1
                        };
                        let buf =
                            self.mla_take_buf(&ms.fa_out_buf, seq_len * n_heads * kv_lora);
                        let out = if splits > 1 {
                            let seq_pad = seq_len.div_ceil(fa_br) * fa_br;
                            let r_total = seq_pad * n_heads;
                            let want = splits * r_total;
                            let mp = self.mla_take_buf(&ms.fa_m_parts, want);
                            let lp = self.mla_take_buf(&ms.fa_l_parts, want);
                            let ap = self.mla_take_buf(&ms.fa_acc_parts, want * kv_lora);
                            let out = tempura_kernels::cutile_mla::flash_attn_mla_split_dev(
                                q_lat.as_ref().unwrap(),
                                &Self::mla_flat(&q_pe_rot),
                                &k_pool,
                                &block_table,
                                &kv_len_dev,
                                buf,
                                mp.clone(),
                                lp.clone(),
                                ap.clone(),
                                seq_len,
                                kv_len,
                                n_heads,
                                kv_lora,
                                rope_d,
                                pool_d,
                                attn_scale,
                                splits,
                                stream,
                            )
                            .expect("MLA GPU: split paged attention failed");
                            *ms.fa_m_parts.borrow_mut() = Some(mp);
                            *ms.fa_l_parts.borrow_mut() = Some(lp);
                            *ms.fa_acc_parts.borrow_mut() = Some(ap);
                            out
                        } else {
                            tempura_kernels::cutile_mla::flash_attn_mla_dev(
                                q_lat.as_ref().unwrap(),
                                &Self::mla_flat(&q_pe_rot),
                                &k_pool,
                                &block_table,
                                &kv_len_dev,
                                buf,
                                seq_len,
                                kv_len,
                                n_heads,
                                kv_lora,
                                rope_d,
                                pool_d,
                                attn_scale,
                                stream,
                            )
                            .expect("MLA GPU: split-width paged attention failed")
                        };
                        *ms.fa_out_buf.borrow_mut() = Some(out.clone());
                        out
                    } else {
                        self.flash_attn
                            .prefill_attention_device_paged(
                                &q_attn,
                                &k_pool,
                                &v_pool,
                                &block_table,
                                &kv_len_dev,
                                seq_len,
                                kv_len,
                                n_heads,
                                1,
                                pool_d,
                                attn_scale,
                                stream,
                                &mut self.prefill_attn_scratch.borrow_mut(),
                                None,
                            )
                            .expect("MLA GPU: paged attention failed")
                    }
                }
                _ => panic!("MLA GPU: non-f32 KV pool"),
            };

            // -- v_b up-projection -> attn_out [seq, vo_dim] ------------------
            // (batched: ONE cutile_mla_vproj launch for all heads, reading
            // the split-width FA's [seq*n_heads, kv_lora] latent output
            // strided and writing attn_out directly)
            let mut attn_out = self.mla_take_buf(&ms.attn_out_buf, seq_len * vo_dim);
            if batched {
                let vb_blob = ms.vb_blobs.borrow().get(&vb_name).cloned().unwrap();
                let out = tempura_kernels::cutile_mla::mla_vproj_dev(
                    &attn_flat,
                    &vb_blob,
                    attn_out,
                    seq_len,
                    n_heads,
                    kv_lora,
                    v_head_d,
                    stream,
                )
                .expect("MLA GPU: batched v_b up-projection failed");
                *ms.attn_out_buf.borrow_mut() = Some(out.clone());
                attn_out = out;
                if mla_trace && layer == 0 {
                    self.nan_report("mla L0 attn_out (batched)", &attn_out);
                }
            } else {
                for hd in 0..n_heads {
                let lat = {
                    let buf = self.mla_take_buf(&ms.lat_buf, seq_len * kv_lora);
                    let buf = tempura_kernels::cutile_elementwise::gather_off_dev(
                        &Self::mla_flat(&attn_flat),
                        buf,
                        seq_len,
                        n_heads * pool_d,
                        hd * pool_d,
                        kv_lora,
                        c,
                        stream,
                    )
                    .expect("MLA GPU: attn latent gather failed");
                    *ms.lat_buf.borrow_mut() = Some(buf.clone());
                    buf
                };
                let vb_h = format!("{vb_name}.h{hd}");
                let v_h = self.mla_gemm(
                    &self.mla_gemm_in(&lat, kv_lora, kv_lora, seq_len, &vb_h),
                    &vb_h,
                    seq_len,
                    v_head_d,
                );
                if mla_trace && layer == 0 {
                    self.nan_report(&format!("mla L0 v_h head{hd}"), &Self::mla_flat(&v_h));
                    self.nan_report(&format!("mla L0 lat head{hd}"), &lat);
                }
                attn_out = tempura_kernels::cutile_elementwise::scatter_off_dev(
                    &Self::mla_flat(&v_h),
                    attn_out,
                    seq_len,
                    vo_dim,
                    hd * v_head_d,
                    v_head_d,
                    c,
                    stream,
                )
                .expect("MLA GPU: v_b scatter failed");
                }
                *ms.attn_out_buf.borrow_mut() = Some(attn_out.clone());
            }
            let attn_out = attn_out.clone();
            if std::env::var("TEMPURA_MLA_DUMP").is_ok() && layer == 0 {
                let attn_h = self.download_device_tensor(&Self::mla_flat(&attn_flat));
                let mut attn_latent = vec![0.0f32; seq_len * n_heads * kv_lora];
                let src_stride = if batched { kv_lora } else { pool_d };
                for t in 0..seq_len {
                    for hd in 0..n_heads {
                        let src = (t * n_heads + hd) * src_stride;
                        let dst = (t * n_heads + hd) * kv_lora;
                        attn_latent[dst..dst + kv_lora]
                            .copy_from_slice(&attn_h[src..src + kv_lora]);
                    }
                }
                std::fs::write(
                    "/tmp/mla-dump-attn_latent.gpu.bin",
                    attn_latent
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap();
                let attn_out_h = self.download_device_tensor(&Self::mla_flat(&attn_out));
                std::fs::write(
                    "/tmp/mla-dump-attn_out_m.gpu.bin",
                    attn_out_h
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap();
                eprintln!("[MLA GPU DUMP] attn tensors written");
            }
            if mla_trace && layer < 2 {
                self.nan_report(&format!("mla L{layer} attn_flat"), &Self::mla_flat(&attn_flat));
                self.nan_report(&format!("mla L{layer} attn_out"), &attn_out);
            }

            // -- o_proj + residual --------------------------------------------
            let o_dev = self.mla_gemm(
                &self.mla_gemm_in(&attn_out, vo_dim, vo_dim, seq_len, &format!("{p}.self_attn.o_proj.weight")),
                &format!("{p}.self_attn.o_proj.weight"),
                seq_len,
                h,
            );
            let o_padded = self.mla_pad_rows(&o_dev, h, h_pad, seq_len);
            hidden_dev = add(&hidden_dev, &o_padded, seq_len * h_pad);
            if mla_trace && layer < 2 {
                self.nan_report(&format!("mla L{layer} post-attn hidden"), &hidden_dev);
            }

            // -- FFN ------------------------------------------------------------
            let normed2 = rmsnorm(
                hidden_dev.clone(),
                &format!("{p}.post_attention_layernorm.weight"),
                seq_len,
                h,
                &self.prefill_post_attn_norm_scratch,
            );
            let normed2_h = self.mla_pad_rows(&normed2, h_pad, h, seq_len);
            let dense_layer = ds.is_none()
                || layer < ds.unwrap().leading_dense_layers
                || self.device_weights.get(&format!("{p}.mlp.gate.weight")).is_none();

            if dense_layer {
                let gate = self.mla_gemm(
                    &self.mla_gemm_in(&normed2_h, h, h, seq_len, &format!("{p}.mlp.gate_proj.weight")),
                    &format!("{p}.mlp.gate_proj.weight"),
                    seq_len,
                    cfg.intermediate_size,
                );
                let up = self.mla_gemm(
                    &self.mla_gemm_in(&normed2_h, h, h, seq_len, &format!("{p}.mlp.up_proj.weight")),
                    &format!("{p}.mlp.up_proj.weight"),
                    seq_len,
                    cfg.intermediate_size,
                );
                let act = silu(&Self::mla_flat(&gate), &Self::mla_flat(&up), seq_len, cfg.intermediate_size);
                let down = self.mla_gemm(
                    &self.mla_gemm_in(&act, cfg.intermediate_size, cfg.intermediate_size, seq_len, &format!("{p}.mlp.down_proj.weight")),
                    &format!("{p}.mlp.down_proj.weight"),
                    seq_len,
                    h,
                );
                let down_padded = self.mla_pad_rows(&down, h, h_pad, seq_len);
                hidden_dev = add(&hidden_dev, &down_padded, seq_len * h_pad);
            } else {
                hidden_dev = self.forward_mla_moe(
                    layer,
                    &p,
                    &normed2_h,
                    hidden_dev,
                    seq_len,
                    h,
                    h_pad,
                    e_inter,
                    e_inter_q6k,
                    s_inter,
                    qweights,
                );
            }
            if mla_trace {
                self.nan_report(&format!("mla L{layer} post-ffn hidden"), &hidden_dev);
                let h = self.download_device_tensor(&Self::mla_flat(&hidden_dev));
                for t in 0..seq_len {
                    let row = &h[t * h_pad..(t + 1) * h_pad];
                    eprintln!(
                        "[MLA GPU L{layer:02}] post-ffn tok{t} norm={:.4}",
                        row.iter().map(|v| v * v).sum::<f32>().sqrt()
                    );
                }
            }
        }

        // --- final norm + lm_head (the g4 last-row contract) ------------------
        let last_dev: Arc<Tensor<f32>> = if seq_len == 1 {
            hidden_dev.clone()
        } else {
            let last_flat: Arc<Tensor<f32>> = {
                let mut lr = self.prefill_last_row.borrow_mut();
                match lr.take() {
                    Some(arc) => match Arc::try_unwrap(arc) {
                        Ok(tensor) => Arc::new(
                            tensor
                                .reshape(&[h_pad])
                                .expect("MLA GPU: last-row reshape failed"),
                        ),
                        Err(arc_back) => {
                            *lr = Some(arc_back);
                            Arc::new(
                                api::zeros::<f32>(&[h_pad])
                                    .sync_on(stream)
                                    .expect("MLA GPU: last-row fallback alloc failed"),
                            )
                        }
                    },
                    None => Arc::new(
                        api::zeros::<f32>(&[h_pad])
                            .sync_on(stream)
                            .expect("MLA GPU: last-row first alloc failed"),
                    ),
                }
            };
            *self.prefill_last_row.borrow_mut() = Some(last_flat.clone());
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    last_flat.device_pointer().cu_deviceptr(),
                    hidden_dev.device_pointer().cu_deviceptr()
                        + (((seq_len - 1) * h_pad) as u64 * 4),
                    h_pad,
                    stream,
                )
                .expect("MLA GPU: last-row D->D copy failed");
            }
            last_flat
        };
        let last_normed = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                last_dev,
                self.norm_weights.get("model.norm.weight").unwrap(),
                1,
                h,
                h_pad,
                eps,
                &mut self.final_norm_scratch.borrow_mut(),
            )
            .expect("MLA GPU: final norm failed");
        let logits_dev = self.lm_head_gemm(&last_normed, 1, SLOT_LOGITS);
        self.download_logits(&logits_dev)
    }

    /// Device-side MoE routing (mla-fast4): launches
    /// [`tempura_kernels::cutile_elementwise::moe_route_dev`] on the
    /// on-device router logits and returns the persistent [n_used]
    /// selection tensors -- the per-layer router D2H sync is GONE on the
    /// fully-grouped decode arm. The selection bias is uploaded once per
    /// layer (zeros for softmax gating / no-bias models, matching the
    /// host routing's `if sigmoid_gating` guard).
    fn mla_route_moe(
        &self,
        layer: usize,
        p: &str,
        logits_dev: &Arc<Tensor<f32>>,
        n_experts: usize,
        n_used: usize,
        ds: crate::config::DeepSeekMoeConfig,
        qweights: &QuantizedWeights,
    ) -> (Arc<Tensor<i32>>, Arc<Tensor<f32>>) {
        let stream = self.matmul.stream();
        let ms = self.mla.as_ref().unwrap();
        let bias: Arc<Tensor<f32>> = {
            let mut m = ms.moe_route_bias.borrow_mut();
            if !m.contains_key(&layer) {
                let v: Vec<f32> = if ds.sigmoid_gating {
                    qweights
                        .get_f32(&format!("{p}.mlp.exp_probs_bias.weight"))
                        .map(|b| b.to_vec())
                        .unwrap_or_else(|| vec![0.0; n_experts])
                } else {
                    vec![0.0; n_experts]
                };
                let t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(stream)
                    .expect("MLA GPU: moe route bias upload failed")
                    .into();
                m.insert(layer, t.clone());
            }
            m.get(&layer).unwrap().clone()
        };
        let (se, sw) = {
            let mut e = ms.moe_sel_expert.borrow_mut();
            if e.as_ref().map(|t| t.size() != n_used).unwrap_or(true) {
                *e = Some(
                    api::zeros::<i32>(&[n_used])
                        .sync_on(stream)
                        .expect("MLA GPU: moe sel_expert alloc failed")
                        .into(),
                );
            }
            let mut w = ms.moe_sel_weight.borrow_mut();
            if w.as_ref().map(|t| t.size() != n_used).unwrap_or(true) {
                *w = Some(
                    api::zeros::<f32>(&[n_used])
                        .sync_on(stream)
                        .expect("MLA GPU: moe sel_weight alloc failed")
                        .into(),
                );
            }
            (e.as_ref().unwrap().clone(), w.as_ref().unwrap().clone())
        };
        let sc_buf = {
            let mut c = ms.moe_route_score.borrow_mut();
            if c.as_ref().map(|t| t.size() != n_experts).unwrap_or(true) {
                *c = Some(
                    api::zeros::<f32>(&[n_experts])
                        .sync_on(stream)
                        .expect("MLA GPU: moe route score buf alloc failed")
                        .into(),
                );
            }
            c.as_ref().unwrap().clone()
        };
        let mk_buf = {
            let mut c = ms.moe_route_mask.borrow_mut();
            if c.as_ref().map(|t| t.size() != n_experts).unwrap_or(true) {
                *c = Some(
                    api::zeros::<f32>(&[n_experts])
                        .sync_on(stream)
                        .expect("MLA GPU: moe route mask buf alloc failed")
                        .into(),
                );
            }
            c.as_ref().unwrap().clone()
        };
        tempura_kernels::cutile_elementwise::moe_route_dev(
            logits_dev,
            &bias,
            &se,
            &sw,
            &sc_buf,
            &mk_buf,
            n_experts,
            n_used,
            ds.sigmoid_gating,
            ds.weights_norm,
            ds.routed_scaling_factor.unwrap_or(1.0),
            stream,
        )
        .expect("MLA GPU: device moe routing failed");
        (se, sw)
    }

    /// The deepseek MoE block on GPU (eager): router GEMM on device, host
    /// routing (the exact CPU semantics -- softmax/sigmoid gating,
    /// selection bias, top-k, weights_norm, routed scale), shared experts
    /// as ONE fused FFN, then per-expert gathered gate/up/down GEMMs with
    /// a race-free scatter-accumulate (one expert at a time; within an
    /// expert every token has at most one row).
    #[allow(clippy::too_many_arguments)]
    fn forward_mla_moe(
        &self,
        layer: usize,
        p: &str,
        normed2_h: &Arc<Tensor<f32>>, // [seq, h] compact
        hidden_dev: Arc<Tensor<f32>>, // [seq, h_pad]
        seq_len: usize,
        h: usize,
        h_pad: usize,
        e_inter: usize,
        e_inter_q6k: usize,
        s_inter: usize,
        qweights: &QuantizedWeights,
    ) -> Arc<Tensor<f32>> {
        let cfg = &self.config;
        let ms = self.mla.as_ref().unwrap();
        let ds = cfg.deepseek_moe.unwrap();
        let stream = self.matmul.stream();
        let c = ms.c_tile;
        let n_experts = cfg.n_experts;
        let n_used = cfg.n_experts_used;

        // -- router (device GEMM -> device or host routing) -----------------
        let router_name = format!("{p}.mlp.gate.weight");
        let logits_dev = self.mla_gemm(
            &self.mla_gemm_in(normed2_h, h, h, seq_len, &router_name),
            &router_name,
            seq_len,
            n_experts,
        );

        // The fully-grouped decode arm (mla-fast4): grouped Q4K gate/up +
        // grouped Q6K down + DEVICE-side routing (cutile_moe_route) -- no
        // router D2H, no host routing, no metadata uploads. The bisect
        // chain: TEMPURA_NO_MOE_ROUTE=1 keeps host routing with the
        // grouped downs; TEMPURA_NO_Q6K_MOE_GROUPED=1 additionally falls
        // back to the per-slot down loop (which needs host selections);
        // TEMPURA_NO_MOE_GROUPED=1 falls all the way back to per-expert.
        let dbn = format!("{p}.mlp.moe_blob.down");
        let down_grouped = self
            .oxide_q6k_gemv
            .as_ref()
            .map(|o| o.has_kpar_moe())
            .unwrap_or(false)
            && self.device_weights_q6k.contains_key(&dbn)
            && std::env::var("TEMPURA_NO_Q6K_MOE_GROUPED").as_deref() != Ok("1");
        let grouped_pre = seq_len == 1
            && n_used <= 16
            && std::env::var("TEMPURA_NO_MOE_GROUPED").as_deref() != Ok("1")
            && self
                .oxide_q4k_gemv
                .as_ref()
                .map(|o| o.has_kpar_moe())
                .unwrap_or(false)
            && self
                .device_weights_q4k
                .contains_key(&format!("{p}.mlp.moe_blob.gate"))
            && self
                .device_weights_q4k
                .contains_key(&format!("{p}.mlp.moe_blob.up"));
        let route_grouped = grouped_pre
            && down_grouped
            && n_experts.is_power_of_two()
            && std::env::var("TEMPURA_NO_MOE_ROUTE").as_deref() != Ok("1");

        // Device routing output (route_grouped only): the persistent
        // selection tensors the grouped kernels read.
        let mut route_sel: Option<(Arc<Tensor<i32>>, Arc<Tensor<f32>>)> = None;
        let router_logits: Vec<f32>;
        let bias: Option<Vec<f32>>;
        let scale = ds.routed_scaling_factor.unwrap_or(1.0);
        let mut selections: Vec<Vec<(usize, f32)>> = Vec::with_capacity(seq_len);
        let moe_trace = std::env::var("TEMPURA_MLA_TRACE").is_ok() && layer == 1;

        if route_grouped {
            route_sel = Some(self.mla_route_moe(
                layer,
                p,
                &logits_dev,
                n_experts,
                n_used,
                ds,
                qweights,
            ));
            router_logits = Vec::new();
            bias = None;
        } else {
            router_logits = self.download_device_tensor(&logits_dev);
            assert_eq!(router_logits.len(), seq_len * n_experts);

            // V3 selection bias (e_score_correction_bias): biases SELECTION
            // only, weights stay unbiased.
            bias = if ds.sigmoid_gating {
                qweights
                    .get_f32(&format!("{p}.mlp.exp_probs_bias.weight"))
                    .map(|b| b.to_vec())
            } else {
                None
            };
        }

        // Host routing: per token, the selected (expert, weight) list.
        if route_sel.is_none() {
            for t in 0..seq_len {
            let logits = &router_logits[t * n_experts..(t + 1) * n_experts];
            let scores: Vec<f32> = if ds.sigmoid_gating {
                logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect()
            } else {
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                exps.iter().map(|e| e / sum).collect()
            };
            let mut indexed: Vec<(usize, f32)> =
                scores.iter().copied().enumerate().collect();
            if let Some(ref b) = bias {
                for (i, s) in indexed.iter_mut().enumerate() {
                    s.1 += b[i];
                }
            }
            indexed.sort_by(|a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            indexed.truncate(n_used);
            let mut weights: Vec<f32> = indexed.iter().map(|(i, _)| scores[*i]).collect();
            if ds.weights_norm {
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
            if moe_trace && t == seq_len - 1 {
                eprintln!(
                    "[MLA GPU L1 MoE] tok{t} top6={:?} w={:?}",
                    indexed.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
                    weights.iter().copied().collect::<Vec<_>>()
                );
            }
            selections.push(
                indexed
                    .iter()
                    .map(|(i, _)| *i)
                    .zip(weights.iter().copied())
                    .collect(),
            );
            }
        }

        // The padded [seq, h_pad] ffn input for the row gathers.
        let normed2_pad = self.mla_pad_rows(normed2_h, h, h_pad, seq_len);
        if moe_trace {
            let v = self.download_device_tensor(&Self::mla_flat(&normed2_pad));
            let last = &v[(seq_len - 1) * h_pad..seq_len * h_pad];
            eprintln!(
                "[MLA GPU L1 MoE] ffn_input norm={:.4} [0..4]={:?}",
                last.iter().map(|x| x * x).sum::<f32>().sqrt(),
                &last[..4]
            );
        }

        // -- shared experts: ONE fused FFN, the initial accumulator ---------
        let mut acc_slot = 0usize;
        let mut acc: Arc<Tensor<f32>> = if s_inter > 0 {
            let gate = self.mla_gemm(
                &self.mla_gemm_in(normed2_h, h, h, seq_len, &format!("{p}.mlp.shared_experts.gate_proj.weight")),
                &format!("{p}.mlp.shared_experts.gate_proj.weight"),
                seq_len,
                s_inter,
            );
            let up = self.mla_gemm(
                &self.mla_gemm_in(normed2_h, h, h, seq_len, &format!("{p}.mlp.shared_experts.up_proj.weight")),
                &format!("{p}.mlp.shared_experts.up_proj.weight"),
                seq_len,
                s_inter,
            );
            let act = {
                let mut bufs = ms.silu_bufs.borrow_mut();
                // Bounded (the 2026-12-01d OOM fix): the size-only key grows
                // one entry per distinct expert row count -- evict the whole
                // (Arc-valued) map at the cap; live tensors survive via Arcs.
                if bufs.len() > 24 {
                    bufs.clear();
                }
                let e = bufs.entry(seq_len * s_inter).or_insert(None);
                let out = self
                    .cutile_elementwise
                    .silu_mul_device_scratch(
                        &Self::mla_flat(&gate),
                        &Self::mla_flat(&up),
                        seq_len,
                        s_inter,
                        e,
                        stream,
                    )
                    .expect("MLA GPU: shared SiLU failed");
                *e = Some(out.clone());
                out
            };
            let down = self.mla_gemm(
                &self.mla_gemm_in(&act, s_inter, s_inter, seq_len, &format!("{p}.mlp.shared_experts.down_proj.weight")),
                &format!("{p}.mlp.shared_experts.down_proj.weight"),
                seq_len,
                h,
            );
            self.mla_pad_rows(&down, h, h_pad, seq_len)
        } else {
            // no shared experts: start from a zeroed accumulator
            let buf = {
                let mut moe_acc = ms.moe_acc.borrow_mut();
                moe_acc[0]
                    .take()
                    .and_then(|arc| Arc::try_unwrap(arc).ok())
                    .filter(|t| t.size() == seq_len * h_pad)
                    .map(Arc::new)
                    .unwrap_or_else(|| {
                        Arc::new(
                            api::zeros::<f32>(&[seq_len * h_pad])
                                .sync_on(stream)
                                .expect("MLA GPU: moe acc alloc failed"),
                        )
                    })
            };
            self.mla_zero(&buf, seq_len * h_pad);
            buf
        };

        // -- routing metadata: ONE upload per layer ------------------------
        // Rows sorted by expert (counting sort) + the per-(token, slot)
        // selection arrays: replaces the 3 x per-expert H2D uploads
        // (idx/inv/w x 64 experts x 26 layers per forward) with 5 small
        // tensors.  TEMPURA_NO_MOE_SEL=1 bisects to the per-expert upload
        // path (same host routing, same accum op order).
        let sel_meta = std::env::var("TEMPURA_NO_MOE_SEL").as_deref() != Ok("1");
        // Under device routing (route_grouped) the selection tensors come
        // from cutile_moe_route; the per-expert-only metadata (counts/
        // starts/row_token/sel_row) is NEVER read (the grouped arm returns
        // before the per-expert loop) -- empty dummies.
        let mut counts = vec![0usize; n_experts];
        let mut starts = vec![0i32; n_experts + 1];
        let (row_token_dev, sel_row_dev, sel_expert_dev, sel_weight_dev): (
            Arc<Tensor<i32>>,
            Arc<Tensor<i32>>,
            Arc<Tensor<i32>>,
            Arc<Tensor<f32>>,
        ) = if let Some((se, sw)) = route_sel.as_ref() {
            let dummy: Arc<Tensor<i32>> = api::zeros::<i32>(&[1])
                .sync_on(stream)
                .expect("MLA GPU: moe meta dummy alloc failed")
                .into();
            (dummy.clone(), dummy, se.clone(), sw.clone())
        } else {
            for sel in &selections {
                for &(ex, _) in sel {
                    counts[ex] += 1;
                }
            }
            for e in 0..n_experts {
                starts[e + 1] = starts[e] + counts[e] as i32;
            }
            let mut row_token = vec![0i32; starts[n_experts] as usize];
            let mut fill = starts[..n_experts].to_vec();
            let mut sel_expert = vec![0i32; seq_len * n_used];
            let mut sel_weight = vec![0.0f32; seq_len * n_used];
            let mut sel_row = vec![-1i32; seq_len * n_used];
            for (t, sel) in selections.iter().enumerate() {
                for (k, &(ex, w)) in sel.iter().enumerate() {
                    sel_expert[t * n_used + k] = ex as i32;
                    sel_weight[t * n_used + k] = w;
                    let r = fill[ex];
                    fill[ex] += 1;
                    row_token[r as usize] = t as i32;
                    // expert-LOCAL row (the gathered activation's row index):
                    // moe_accum_sel indexes the per-expert src, so subtract
                    // the expert's start offset from the global row.
                    sel_row[t * n_used + k] = r - starts[ex];
                }
            }
            let up_i32 = |v: Vec<i32>| -> Arc<Tensor<i32>> {
                api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(stream)
                    .expect("MLA GPU: moe meta upload failed")
                    .into()
            };
            let up_f32 = |v: Vec<f32>| -> Arc<Tensor<f32>> {
                api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(stream)
                    .expect("MLA GPU: moe meta upload failed")
                    .into()
            };
            (
                up_i32(row_token),
                up_i32(sel_row),
                up_i32(sel_expert),
                up_f32(sel_weight),
            )
        };

        // -- grouped decode arm (m=1) --------------------------------------
        // gate+up for ALL selected experts in ONE grouped kpar8 launch
        // each (the per-expert chain was 234k q4k_gemv launches = 13% of
        // GPU time + their host gaps, nsys 2026-12-01c), per-slot Q6K
        // downs, ONE slot-major combine over the shared-expert
        // accumulator. TEMPURA_NO_MOE_GROUPED=1 bisects to the per-expert
        // loop below (same host routing, same selections).
        let gbn = format!("{p}.mlp.moe_blob.gate");
        let ubn = format!("{p}.mlp.moe_blob.up");
        let grouped = grouped_pre;
        if grouped {
            let ox = self.oxide_q4k_gemv.as_ref().unwrap();
            let bw_g = self.device_weights_q4k.get(&gbn).unwrap();
            let bw_u = self.device_weights_q4k.get(&ubn).unwrap();
            let k = bw_g.k_blocks * Q4K_BLOCK_SIZE;
            let qs = {
                let mut m = ms.moe_x_qs.borrow_mut();
                m.get(&k).cloned().unwrap_or_else(|| {
                    let t: Arc<Tensor<u32>> = api::zeros::<u32>(&[k / 4])
                        .sync_on(stream)
                        .expect("MLA GPU: moe qs alloc failed")
                        .into();
                    m.insert(k, t.clone());
                    t
                })
            };
            let ds = {
                let mut m = ms.moe_x_ds.borrow_mut();
                m.get(&k).cloned().unwrap_or_else(|| {
                    let t: Arc<Tensor<u32>> = api::zeros::<u32>(&[k / 32])
                        .sync_on(stream)
                        .expect("MLA GPU: moe ds alloc failed")
                        .into();
                    m.insert(k, t.clone());
                    t
                })
            };
            let g_out = self.mla_take_buf(&ms.moe_g_out, n_used * e_inter);
            ox.forward_moe_grouped_rows(
                normed2_h,
                0,
                &bw_g.tensor,
                &sel_expert_dev,
                &g_out,
                0,
                n_used,
                e_inter,
                bw_g.k_blocks,
                0,
                &qs,
                &ds,
            )
            .expect("MLA GPU: grouped gate failed");
            *ms.moe_g_out.borrow_mut() = Some(g_out.clone());
            let u_out = self.mla_take_buf(&ms.moe_u_out, n_used * e_inter);
            ox.forward_moe_grouped_rows(
                normed2_h,
                0,
                &bw_u.tensor,
                &sel_expert_dev,
                &u_out,
                0,
                n_used,
                e_inter,
                bw_u.k_blocks,
                0,
                &qs,
                &ds,
            )
            .expect("MLA GPU: grouped up failed");
            *ms.moe_u_out.borrow_mut() = Some(u_out.clone());
            let act = {
                let mut bufs = ms.silu_bufs.borrow_mut();
                // Bounded (the 2026-12-01d OOM fix): the size-only key grows
                // one entry per distinct expert row count -- evict the whole
                // (Arc-valued) map at the cap; live tensors survive via Arcs.
                if bufs.len() > 24 {
                    bufs.clear();
                }
                                let e = bufs.entry(n_used * e_inter).or_insert(None);
                let out = self
                    .cutile_elementwise
                    .silu_mul_device_scratch(&g_out, &u_out, n_used, e_inter, e, stream)
                    .expect("MLA GPU: grouped expert SiLU failed");
                *e = Some(out.clone());
                out
            };
            // per-slot Q6K downs: the grouped q6k moe kernel (mla-fast4)
            // -- ONE launch over the contiguous down blob, reading the
            // silu rows (staged zero-padded to the stored K) and writing
            // the slot-major [n_used, h_pad] rows directly. The kernel is
            // kpar8_db verbatim per (slot, neuron) -- bit-identical to
            // the per-slot mla_gemm chain (which routes through the db
            // GEMV by default) on the same blob bytes.
            // TEMPURA_NO_Q6K_MOE_GROUPED=1 bisects to the per-slot loop
            // (6 GEMV launches + 12 D->D copies; host selections required
            // -- device routing turns off with it).
            debug_assert!(
                route_sel.is_some() || !selections.is_empty(),
                "MLA GPU: per-slot down bisect needs host routing"
            );
            let slots = self.mla_take_buf(&ms.moe_slots, n_used * h_pad);
            let slots_ptr = slots.device_pointer().cu_deviceptr();
            if down_grouped {
                let bw_d = self.device_weights_q6k.get(&dbn).unwrap();
                let stage = self.mla_take_buf(&ms.moe_down_x, n_used * e_inter_q6k);
                let stage_ptr = stage.device_pointer().cu_deviceptr();
                let act_ptr = act.device_pointer().cu_deviceptr();
                for slot in 0..n_used {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            stage_ptr + ((slot * e_inter_q6k) as u64 * 4),
                            act_ptr + ((slot * e_inter) as u64 * 4),
                            e_inter,
                            stream,
                        )
                        .expect("MLA GPU: moe down stage copy failed");
                    }
                }
                *ms.moe_down_x.borrow_mut() = Some(stage.clone());
                self.oxide_q6k_gemv
                    .as_ref()
                    .unwrap()
                    .forward_moe_grouped_rows(
                        &stage,
                        0,
                        &bw_d.tensor,
                        &sel_expert_dev,
                        &slots,
                        0,
                        n_used,
                        h,
                        bw_d.k_blocks,
                        e_inter_q6k,
                        h_pad,
                    )
                    .expect("MLA GPU: grouped q6k down failed");
            } else {
                for (slot, &(ex, _)) in selections[0].iter().enumerate() {
                    let down_name = format!("{p}.mlp.experts.{ex}.down_proj.weight");
                    // stage silu row `slot` into the keyed zero-padded
                    // [1, e_inter_q6k] GEMV input (silu rows are e_inter
                    // strided; the pad tail stays zero across steps).
                    let stage = {
                        let mut bufs = ms.gemv_pad_bufs.borrow_mut();
                        match bufs.get(&(1, e_inter_q6k)) {
                            Some(b) => b.clone(),
                            None => {
                                let b: Arc<Tensor<f32>> = api::zeros::<f32>(&[e_inter_q6k])
                                    .sync_on(stream)
                                    .expect("MLA GPU: moe down stage alloc failed")
                                    .into();
                                bufs.insert((1, e_inter_q6k), b.clone());
                                b
                            }
                        }
                    };
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            stage.device_pointer().cu_deviceptr(),
                            act.device_pointer().cu_deviceptr() + ((slot * e_inter) as u64 * 4),
                            e_inter,
                            stream,
                        )
                        .expect("MLA GPU: moe down stage copy failed");
                    }
                    let down = self.mla_gemm(
                        &self.mla_gemm_in(&stage, e_inter, e_inter_q6k, 1, &down_name),
                        &down_name,
                        1,
                        h,
                    );
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            slots_ptr + ((slot * h_pad) as u64 * 4),
                            down.device_pointer().cu_deviceptr(),
                            h,
                            stream,
                        )
                        .expect("MLA GPU: moe slot copy failed");
                    }
                }
            }
            *ms.moe_slots.borrow_mut() = Some(slots.clone());
            // ONE slot-major combine over the shared-expert accumulator
            // (fixed ascending slot order -- deterministic; a sum-order
            // class change vs the per-expert accumulate, ppl-gated).
            let dst_slot = 1 - acc_slot;
            let dst = {
                let mut moe_acc = ms.moe_acc.borrow_mut();
                let buf = moe_acc[dst_slot]
                    .take()
                    .and_then(|arc| Arc::try_unwrap(arc).ok())
                    .filter(|t| t.size() == seq_len * h_pad)
                    .map(Arc::new)
                    .unwrap_or_else(|| {
                        Arc::new(
                            api::zeros::<f32>(&[seq_len * h_pad])
                                .sync_on(stream)
                                .expect("MLA GPU: moe acc alloc failed"),
                        )
                    });
                buf
            };
            let out = tempura_kernels::cutile_elementwise::moe_weighted_rows_dev(
                &acc,
                &slots,
                &sel_weight_dev,
                dst,
                n_used,
                h_pad,
                c,
                stream,
            )
            .expect("MLA GPU: moe weighted combine failed");
            {
                let mut moe_acc = ms.moe_acc.borrow_mut();
                moe_acc[dst_slot] = Some(out.clone());
                moe_acc[acc_slot] = Some(acc.clone());
            }
            let mut bufs = ms.add_bufs.borrow_mut();
            let e = bufs.entry(seq_len * h_pad).or_insert(None);
            return self.add_device_scratch(&hidden_dev, &out, seq_len * h_pad, e);
        }

        // -- routed experts --------------------------------------------------
        for e in 0..n_experts {
            let n_e = counts[e];
            if n_e == 0 {
                continue;
            }
            // device uploads: gather idx [n_e], inverse idx [seq], weights [seq]
            // (the per-expert bisect path; the sel_meta path reads the
            // shared routing-metadata tensors instead)
            let (idx_dev, inv_dev, w_dev) = if sel_meta {
                (row_token_dev.clone(), sel_expert_dev.clone(), sel_weight_dev.clone())
            } else {
                let mut rows: Vec<usize> = Vec::with_capacity(n_e);
                let mut wts: Vec<f32> = Vec::with_capacity(n_e);
                for (t, sel) in selections.iter().enumerate() {
                    if let Some(&(_, w)) = sel.iter().find(|&&(ex, _)| ex == e) {
                        rows.push(t);
                        wts.push(w);
                    }
                }
                let idx_dev: Arc<Tensor<i32>> = api::copy_host_vec_to_device(&Arc::new(
                    rows.iter().map(|&r| r as i32).collect::<Vec<i32>>(),
                ))
                .sync_on(stream)
                .expect("MLA GPU: moe idx upload failed")
                .into();
                let mut inv = vec![-1i32; seq_len];
                let mut w_row = vec![0.0f32; seq_len];
                for (r, &t) in rows.iter().enumerate() {
                    inv[t] = r as i32;
                    w_row[t] = wts[r];
                }
                let inv_dev: Arc<Tensor<i32>> =
                    api::copy_host_vec_to_device(&Arc::new(inv))
                        .sync_on(stream)
                        .expect("MLA GPU: moe inv upload failed")
                        .into();
                let w_dev: Arc<Tensor<f32>> =
                    api::copy_host_vec_to_device(&Arc::new(w_row))
                        .sync_on(stream)
                        .expect("MLA GPU: moe w upload failed")
                        .into();
                (idx_dev, inv_dev, w_dev)
            };

            // gather the expert's token rows [n_e, h_pad]
            let x_e = {
                let n = n_e * h_pad;
                // exact size: cutile infers the launch grid from the dst
                // partition (realloc on expert row-count changes; the
                // churn is a recorded perf follow-up)
                let buf = ms
                    .moe_x_buf
                    .borrow_mut()
                    .take()
                    .and_then(|arc| Arc::try_unwrap(arc).ok())
                    .filter(|t| t.size() == n)
                    .map(Arc::new)
                    .unwrap_or_else(|| {
                        Arc::new(
                            api::zeros::<f32>(&[n])
                                .sync_on(stream)
                                .expect("MLA GPU: moe x alloc failed"),
                        )
                    });
                let buf = if sel_meta {
                    tempura_kernels::cutile_elementwise::gather_rows_off_dev(
                        &normed2_pad, buf, &row_token_dev, starts[e] as usize, n_e, h_pad, c, stream,
                    )
                    .expect("MLA GPU: moe row gather failed")
                } else {
                    tempura_kernels::cutile_elementwise::gather_rows_dev(
                        &normed2_pad, buf, &idx_dev, n_e, h_pad, c, stream,
                    )
                    .expect("MLA GPU: moe row gather failed")
                };
                *ms.moe_x_buf.borrow_mut() = Some(buf.clone());
                buf
            };
            let ep = format!("{p}.mlp.experts.{e}");
            let trace_this = moe_trace && e == selections[seq_len - 1].first().map(|s| s.0).unwrap_or(usize::MAX);
            let gate = self.mla_gemm_cell(
                &self.mla_gemm_in(&x_e, h_pad, h_pad, n_e, &format!("{ep}.gate_proj.weight")),
                &format!("{ep}.gate_proj.weight"),
                n_e,
                e_inter,
                0,
            );
            let up = self.mla_gemm_cell(
                &self.mla_gemm_in(&x_e, h_pad, h_pad, n_e, &format!("{ep}.up_proj.weight")),
                &format!("{ep}.up_proj.weight"),
                n_e,
                e_inter,
                1,
            );
            let act = {
                let mut bufs = ms.silu_bufs.borrow_mut();
                // Bounded (the 2026-12-01d OOM fix): the size-only key grows
                // one entry per distinct expert row count -- evict the whole
                // (Arc-valued) map at the cap; live tensors survive via Arcs.
                if bufs.len() > 24 {
                    bufs.clear();
                }
                let e2 = bufs.entry(n_e * e_inter).or_insert(None);
                let out = self
                    .cutile_elementwise
                    .silu_mul_device_scratch(
                        &Self::mla_flat(&gate),
                        &Self::mla_flat(&up),
                        n_e,
                        e_inter,
                        e2,
                        stream,
                    )
                    .expect("MLA GPU: expert SiLU failed");
                *e2 = Some(out.clone());
                out
            };
            if trace_this {
                let g = self.download_device_tensor(&Self::mla_flat(&gate));
                let a = self.download_device_tensor(&Self::mla_flat(&act));
                eprintln!(
                    "[MLA GPU L1 MoE] expert {e} n_e={n_e} gate_b[0..4]={:?} norm={:.4} act_last[0..4]={:?}",
                    &g[..4.min(g.len())],
                    g.iter().map(|v| v * v).sum::<f32>().sqrt(),
                    &a[((n_e - 1) * e_inter)..((n_e - 1) * e_inter + 4)]
                );
            }
            // down: mla_gemm_in pads the [n_e, e_inter] activations to
            // the weight's stored width (Q6K k_store for the re-encoded
            // Q8_0 sources, k_pad for f32) -- the padded tail is zero on
            // both sides, so the extra K contributes exact zeros.
            let down = self.mla_gemm_cell(
                &self.mla_gemm_in(&act, e_inter, e_inter_q6k, n_e, &format!("{ep}.down_proj.weight")),
                &format!("{ep}.down_proj.weight"),
                n_e,
                h,
                0,
            );
            let down_pad = self.mla_pad_rows(&down, h, h_pad, n_e);
            if trace_this {
                let d = self.download_device_tensor(&Self::mla_flat(&down_pad));
                eprintln!(
                    "[MLA GPU L1 MoE] expert {e} down_last[0..4]={:?} norm={:.4}",
                    &d[((n_e - 1) * h_pad)..((n_e - 1) * h_pad + 4)],
                    d[(n_e - 1) * h_pad..n_e * h_pad]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f32>()
                        .sqrt()
                );
                if std::env::var("TEMPURA_MLA_DUMP").is_ok() {
                    let a = self.download_device_tensor(&Self::mla_flat(&act));
                    let dv = self.download_device_tensor(&Self::mla_flat(&down_pad));
                    std::fs::write(
                        format!("/tmp/mla-dump-expert-act.{e}.{n_e}.gpu.bin"),
                        a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                    )
                    .unwrap();
                    std::fs::write(
                        format!("/tmp/mla-dump-expert-down.{e}.{n_e}.gpu.bin"),
                        dv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                    )
                    .unwrap();
                    eprintln!(
                        "[MLA GPU L1 MoE] expert {e} act+down dumped (n_e={n_e}, e_inter={e_inter})"
                    );
                }
            }

            // accumulate into the other ping-pong buffer
            let dst_slot = 1 - acc_slot;
            let dst = {
                let mut moe_acc = ms.moe_acc.borrow_mut();
                let buf = moe_acc[dst_slot]
                    .take()
                    .and_then(|arc| Arc::try_unwrap(arc).ok())
                    .filter(|t| t.size() == seq_len * h_pad)
                    .map(Arc::new)
                    .unwrap_or_else(|| {
                        Arc::new(
                            api::zeros::<f32>(&[seq_len * h_pad])
                                .sync_on(stream)
                                .expect("MLA GPU: moe acc alloc failed"),
                        )
                    });
                buf
            };
            let dst = if sel_meta {
                tempura_kernels::cutile_elementwise::moe_accum_sel_dev(
                    &acc,
                    &down_pad,
                    dst,
                    &sel_expert_dev,
                    &sel_weight_dev,
                    &sel_row_dev,
                    e,
                    n_used,
                    seq_len,
                    h_pad,
                    c,
                    stream,
                )
                .expect("MLA GPU: moe scatter-accumulate failed")
            } else {
                tempura_kernels::cutile_elementwise::moe_accum_dev(
                    &acc,
                    &down_pad,
                    dst,
                    &inv_dev,
                    &w_dev,
                    seq_len,
                    h_pad,
                    c,
                    stream,
                )
                .expect("MLA GPU: moe scatter-accumulate failed")
            };
            {
                let mut moe_acc = ms.moe_acc.borrow_mut();
                moe_acc[dst_slot] = Some(dst.clone());
                moe_acc[acc_slot] = Some(acc.clone());
            }
            acc = dst;
            acc_slot = dst_slot;
        }

        // residual add
        let mut bufs = ms.add_bufs.borrow_mut();
        let e = bufs.entry(seq_len * h_pad).or_insert(None);
        self.add_device_scratch(&hidden_dev, &acc, seq_len * h_pad, e)
    }


    /// prism.hadamard device-side prepare (the GPU twin of the CPU
    /// `HadamardRuntime::prepare`): signs + blockwise FWHT + 1/sqrt(B) over
    /// the activation rows feeding a FOLDED weight. Returns a clone when the
    /// weight is not folded (or no runtime is loaded).
    ///
    /// The transform runs over the activation's FULL row width (h_pad /
    /// inter_pad / the compact inter): H is block-diagonal with block B, the
    /// pad tail is zero, and the padded weight columns are zero, so values in
    /// [0, k) are exact -- the tail blocks transform zeros among themselves.
    /// Signs are defined on [0, k) and padded with +1 beyond.
    fn hd_prepare(
        &self,
        a: &Arc<Tensor<f32>>,
        weight_name: &str,
        m: usize,
    ) -> Arc<Tensor<f32>> {
        let rt = self.hadamard.as_ref().expect("hd_prepare: no runtime");
        if !rt.is_folded(weight_name) || !rt.knob_keep(weight_name) {
            return a.clone();
        }
        // (The GDN out_proj's v-head tiled->grouped permutation is applied
        // by gdn_norm_z's store index on the GPU path -- the host bridge's
        // perm_gdn_v equivalent -- so the signs+FWHT transform below is
        // the complete remaining fold.)
        let shape = a.shape();
        // Rank-2 [m, w] carries the geometry; rank-1 (flat silu outputs,
        // scratch buffers) resolves w = len / m -- both are row-major
        // [m * w] with the gemm's own m.
        let (mm, w) = if shape.len() >= 2 {
            (shape[0] as usize, shape[1] as usize)
        } else {
            let len = shape[0] as usize;
            assert!(len % m == 0, "hd_prepare: rank-1 len {len} not divisible by m {m}");
            (m, len / m)
        };
        assert_eq!(
            mm, m,
            "hd_prepare: activation rows {mm} != gemm m {m} ({weight_name})"
        );
        // The signs key is the weight's true input width k (CPU semantics);
        // the transform width is the activation's row width w >= k.
        let k = self
            .device_weights
            .get(weight_name)
            .map(|d| d.k_raw)
            .or_else(|| {
                self.device_weights_q4k
                    .get(weight_name)
                    .map(|d| d.k_blocks * Q4K_BLOCK_SIZE)
            })
            .or_else(|| {
                self.device_weights_q6k
                    .get(weight_name)
                    .map(|d| d.k_blocks * Q6K_QK)
            })
            .or_else(|| {
                self.device_weights_q2
                    .get(weight_name)
                    .map(|d| d.k_blocks * Q2_0_QK)
            })
            .unwrap_or(w);
        assert!(
            w >= k && w % rt.block_size == 0 && k % rt.block_size == 0,
            "hd_prepare: {weight_name} k={k} w={w} block={}",
            rt.block_size
        );

        // Cached padded sign tensor per (k, w).
        let signs: Arc<Tensor<f32>> = {
            let mut cache = self.hd_signs.borrow_mut();
            cache
                .entry((k, w))
                .or_insert_with(|| {
                    let base = rt.signs.get(&k).expect("hd_prepare: missing signs vector");
                    let mut full = vec![1.0f32; w];
                    full[..k].copy_from_slice(base);
                    let t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(full))
                        .sync_on(self.matmul.stream())
                        .expect("hd_prepare: signs upload failed")
                        .into();
                    t
                })
                .clone()
        };

        // The cutile entries take rank-1 `[-1]` tensors; the gemm-path
        // activations are rank-2 [m, w]. Flatten in (zero-copy view), run
        // the transform, reshape the result back.
        let a_flat: Arc<Tensor<f32>> = a
            .clone()
            .reshape(&[mm * w])
            .expect("hd_prepare: flatten failed")
            .into();
        // DIAGNOSTIC (2026-11-30): the reshape-view input is misread by the
        // transform kernels in the real path (the standalone probe with a
        // fresh upload is bit-exact) -- materialize through a host
        // round-trip under TEMPURA_HD_MATERIALIZE=1.
        let a_mat;
        let a_flat = if std::env::var("TEMPURA_HD_MATERIALIZE").as_deref() == Ok("1") {
            let host = self.download_device_tensor(&a_flat);
            a_mat = Arc::new(
                api::copy_host_vec_to_device(&Arc::new(host))
                    .sync_on(self.matmul.stream())
                    .expect("hd_prepare: materialize upload failed"),
            );
            a_mat
        } else {
            a_flat
        };
        if std::env::var("TEMPURA_DEBUG_HD").is_ok() {
            eprintln!(
                "[hd] {weight_name}: m={m} mm={mm} w={w} k={k} a.shape={:?} flat.shape={:?} \
                 signs.shape={:?} block={}",
                a.shape(),
                a_flat.shape(),
                signs.shape(),
                rt.block_size
            );
        }
        let out = self
            .hd
            .borrow_mut()
            .transform(self.matmul.stream(), &a_flat, mm, w, &signs, rt.block_size)
            .expect("hd_prepare: GPU hadamard transform failed");
        // MATERIALIZE a clean copy: the transform result is a reshape VIEW
        // whose partition-stride metadata confuses some consumers (the m=1
        // coalesced GEMV misread it -- logits decorrelated while the prefill
        // GEMM read the same view correctly; found via the Bonsai 4B probe,
        // 2026-11-29). One extra D2D per transform removes the hazard class.
        let clean: Tensor<f32> = api::zeros::<f32>(&[mm * w])
            .sync_on(self.matmul.stream())
            .expect("hd_prepare: clean alloc failed");
        unsafe {
            cuda_core::memcpy_dtod_async::<f32>(
                clean.device_pointer().cu_deviceptr(),
                out.device_pointer().cu_deviceptr(),
                mm * w,
                self.matmul.stream(),
            )
            .expect("hd_prepare: clean D2D copy failed");
        }
        let out_arc: Arc<Tensor<f32>> = clean
            .reshape(&[mm, w])
            .expect("hd_prepare: reshape failed")
            .into();
        if std::env::var("TEMPURA_DN_DUMP").is_ok() && weight_name.ends_with("mlp.gate_proj.weight") {
            use std::io::Write;
            let host = self.download_device_tensor(&out_arc);
            // [mm, w] row-strided: the first k elements of each row.
            let flat: Vec<f32> = (0..mm)
                .flat_map(|r| host[r * w..r * w + k].iter().copied())
                .collect();
            let mut f = std::fs::File::create("/tmp/ffndmp_gpu_transformed.bin").unwrap();
            for &v in &flat {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        out_arc
    }

    /// Hybrid (attention + DeltaNet) forward, v1: attention and GDN
    /// sublayers run on the HOST (the validated CPU op sequence -- the GPU
    /// attention stack has no qwen35 quirks and the GDN GPU kernel is future
    /// work), FFN sublayers + final norm + lm_head run on the GPU with the
    /// prism.hadamard folded-basis transform hooked into the GEMMs. The KV
    /// cache and DeltaNet state live in the caller's `session` (CPU), so
    /// this path is single-session and CUDA-graph-free.
    ///
    /// Same contract as [`Self::forward`]: returns the LAST token's logits.
    /// Run one DeltaNet sublayer fully on the GPU (the gdn-kernel round):
    /// input RMSNorm -> projections (standard GEMM machinery, hadamard
    /// fold included) -> gates -> conv1d(+hist) -> SiLU/split/L2 ->
    /// row-parallel recurrence -> per-head norm + z-gate -> out_proj.
    /// Semantics mirror `deltanet_host::gdn_sublayer` (probe-gated kernels,
    /// bounded reduce_sum tree order in the three dot products).
    ///
    /// `hidden_dev` is [m * h_pad] flat; returns the out_proj result
    /// [m, h] (BEFORE the residual add, like the host bridge).
    fn gdn_sublayer_gpu(
        &self,
        layer: usize,
        dn_layer_idx: usize,
        hidden_dev: &Arc<Tensor<f32>>,
        m: usize,
        position: usize,
    ) -> Arc<Tensor<f32>> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let heads = cfg.deltanet_num_heads.unwrap_or(cfg.num_kv_heads);
        let hd = cfg.deltanet_head_dim.unwrap_or(cfg.head_dim);
        let dn_dim = heads * hd;
        let eps = cfg.layer_norm_eps;
        let prefix = format!("model.layers.{layer}");
        let stream = self.matmul.stream();

        let mut gdn = self.gdn.borrow_mut();
        let g = gdn.as_mut().expect("gdn_sublayer_gpu: state");
        let geom = g.geom[dn_layer_idx].clone();
        let nk_heads = geom.key_dim / hd;

        // (Session reset happens ONCE PER FORWARD in forward_hybrid --
        // resetting here would wipe earlier layers' rolled history during
        // a position-0 prefill, found via the tiny-config carry test.)
        // TEMPURA_GDN_SYNC=1: synchronize after every stage (localizes
        // async CUDA errors to the offending kernel).
        let stage_sync = |name: &str| {
            if std::env::var("TEMPURA_GDN_SYNC").is_ok() {
                stream.synchronize().expect("sync");
                eprintln!("[gdn-sync] {name} ok");
            }
        };

        // -- input RMSNorm (the FFN-path machinery, h_pad activation) ------
        let in_ln = self
            .norm_weights
            .get(&format!("{prefix}.input_layernorm.weight"))
            .expect("gdn_sublayer_gpu: input_layernorm not pre-uploaded");
        let normed = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                hidden_dev.clone(),
                in_ln,
                m,
                h,
                self.h_pad,
                eps,
                &mut self.prefill_pre_attn_norm_scratch.borrow_mut(),
            )
            .expect("gdn_sublayer_gpu: input RMSNorm failed");

        // -- projections --------------------------------------------------
        let in_proj_name = format!("{prefix}.ssm.in_proj.weight");
        let qkv_name = format!("{prefix}.ssm.qkv_proj.weight");
        let gate_name = format!("{prefix}.ssm.gate_proj.weight");
        let ba_name = format!("{prefix}.ssm.beta_alpha.weight");
        let alpha_name = format!("{prefix}.ssm.alpha.weight");
        let beta_name = format!("{prefix}.ssm.beta.weight");
        let out_proj_name = format!("{prefix}.ssm.out_proj.weight");
        // All GDN projection GEMMs route through gemm_any_d2d_slot: with the
        // native Q2_0 upload the Bonsai GDN tensors live in device_weights_q2
        // (the m=1 oxide GEMV / m>1 rows kernel), exactly like the hybrid FFN
        // (q2-gpu round). The f32 bisect (TEMPURA_NO_Q2_GPU=1) falls through
        // to the exact f32 paths.
        let gemm = |a: &Arc<Tensor<f32>>, name: &str, slot: usize| -> Arc<Tensor<f32>> {
            self.gemm_any_d2d_slot(a, name, m, slot)
        };

        // x = the projection output whose conv-input prefix feeds conv1d;
        // z = the z-gate tensor (in_proj slice or the gate GEMM).
        let (x_dev, x_cols, z_dev, z_cols, z_off) = if geom.has_in_proj {
            let d = gemm(&normed, &in_proj_name, SLOT_GDN_INPROJ);
            (d.clone(), 4 * dn_dim, d, 4 * dn_dim, 3 * dn_dim)
        } else {
            let d = gemm(&normed, &qkv_name, SLOT_GDN_QKV);
            let zt = gemm(&normed, &gate_name, SLOT_GDN_GATE);
            (d, geom.qkv_cols, zt, dn_dim, 0)
        };

        // -- gates (beta sigmoid, alpha softplus*dt*A_log) ----------------
        let dtb = g
            .small
            .get(&format!("{prefix}.ssm.dt_proj.bias"))
            .expect("gdn_sublayer_gpu: dt bias");
        let alog = g
            .small
            .get(&format!("{prefix}.ssm.A_log"))
            .expect("gdn_sublayer_gpu: A_log");
        let (alpha_g, beta_g) = if geom.has_ba {
            let ba = gemm(&normed, &ba_name, SLOT_GDN_BA);
            g.dn
                .gates(stream, &ba, &ba, dtb, alog, m, heads, 2 * heads, heads, 0)
                .expect("gdn_sublayer_gpu: gates")
        } else {
            let a = gemm(&normed, &alpha_name, SLOT_GDN_ALPHA);
            let b = gemm(&normed, &beta_name, SLOT_GDN_BETA);
            g.dn
                .gates(stream, &a, &b, dtb, alog, m, heads, heads, 0, 0)
                .expect("gdn_sublayer_gpu: gates")
        };

        stage_sync("gemms+gates");
        // -- conv1d + history roll ----------------------------------------
        let conv_w = g
            .small
            .get(&format!("{prefix}.ssm.conv1d.weight"))
            .expect("gdn_sublayer_gpu: conv weight");
        let conv_b = g
            .small
            .get(&format!("{prefix}.ssm.conv1d.bias"))
            .expect("gdn_sublayer_gpu: conv bias");
        let cur = g.hist_cur[dn_layer_idx];
        let hist_cur = Arc::new(
            g.hist[dn_layer_idx][cur]
                .take()
                .expect("gdn_sublayer_gpu: hist cur"),
        );
        let conv_out = g
            .dn
            .conv(
                stream,
                &x_dev,
                conv_w,
                &hist_cur,
                conv_b,
                m,
                x_cols,
                geom.conv_dim,
                geom.kernel_size,
            )
            .expect("gdn_sublayer_gpu: conv");
        let hist_next_buf = g.hist[dn_layer_idx][1 - cur]
            .take()
            .expect("gdn_sublayer_gpu: hist next");
        let hist_next = g
            .dn
            .hist_update(
                stream,
                hist_next_buf,
                &x_dev,
                &hist_cur,
                m,
                x_cols,
                geom.conv_dim,
                geom.kernel_size,
            )
            .expect("gdn_sublayer_gpu: hist update");
        // hist_cur's Arc is dead after the launches; the old buffer
        // becomes the next ping-pong target.
        g.hist[dn_layer_idx][cur] = Arc::try_unwrap(hist_cur).ok();
        g.hist[dn_layer_idx][1 - cur] = Some(hist_next);
        g.hist_cur[dn_layer_idx] = 1 - cur;
        stage_sync("conv+hist");
        // -- SiLU + split + L2, then the recurrence ------------------------
        let (q, k, v) = g
            .dn
            .post_conv(stream, conv_out, m, heads, nk_heads, hd, geom.conv_dim, eps)
            .expect("gdn_sublayer_gpu: post_conv");
        let state_t = g.state[dn_layer_idx]
            .take()
            .expect("gdn_sublayer_gpu: state");
        let (state_t, out_t) = g
            .dn
            .recurrent(stream, state_t, q, k, v, alpha_g, beta_g, m, heads, hd)
            .expect("gdn_sublayer_gpu: recurrent");
        g.state[dn_layer_idx] = Some(state_t);

        stage_sync("post_conv+recurrent");
        // -- per-head norm + z gating -> out_proj --------------------------
        let norm_w = g
            .small
            .get(&format!("{prefix}.ssm.norm.weight"))
            .expect("gdn_sublayer_gpu: ssm.norm");
        let nz = g
            .dn
            .norm_z(
                stream,
                out_t,
                &z_dev,
                norm_w,
                m,
                heads,
                hd,
                eps,
                g.v_perm.0,
                g.v_perm.1,
                z_cols,
                z_off,
            )
            .expect("gdn_sublayer_gpu: norm_z");
        let nz_arc = Arc::new(nz);
        // out_proj's stored row width: whichever map holds it (f32 k_pad,
        // or k rounded to the quant block for the packed formats -- the
        // Q2 native upload, q2-gpu round). pad_rows_device zero-pads the
        // norm_z rows up to it; the pad tail contributes exact zeros.
        let out_proj_k = self
            .device_weights
            .get(&out_proj_name)
            .map(|d| d.k_raw)
            .or_else(|| {
                self.device_weights_q4k
                    .get(&out_proj_name)
                    .map(|d| d.k_blocks * Q4K_BLOCK_SIZE)
            })
            .or_else(|| {
                self.device_weights_q6k
                    .get(&out_proj_name)
                    .map(|d| d.k_blocks * Q6K_QK)
            })
            .or_else(|| {
                self.device_weights_q2
                    .get(&out_proj_name)
                    .map(|d| d.k_blocks * Q2_0_QK)
            })
            .expect("gdn_sublayer_gpu: out_proj weight");
        let dn_pad = next_pow2(out_proj_k.div_ceil(BK) * BK);
        let nz_pad = self.pad_rows_device(&nz_arc, dn_dim, dn_pad, m, &self.gdn_pad_scratch);
        let out = if m == 1 {
            // gemm_q2_d2d_slot consumes the flat rank-1 operand (it
            // reshapes internally); the f32 route's gemm_d2d_slot m=1
            // coalesced GEMV likewise takes rank-1 (the hybrid lm_head
            // flattening note, 2026-11-29).
            self.gemm_any_d2d_slot(&nz_pad, &out_proj_name, 1, SLOT_GDN_OUT)
        } else {
            // norm_z emits a flat rank-1 buffer -- the tiled GEMM wants
            // rank-2 [m, dn_pad].
            let a2: Arc<Tensor<f32>> = nz_pad
                .clone()
                .reshape(&[m, dn_pad])
                .expect("gdn_sublayer_gpu: out_proj operand reshape")
                .into();
            self.gemm_any_d2d_slot(&a2, &out_proj_name, m, SLOT_GDN_OUT)
        };
        stage_sync("norm_z+out_proj");
        g.dn.ret_arc(nz_arc);
        out
    }

    /// One qwen35-family ATTENTION sublayer on the GPU (the device twin of
    /// `deltanet_host::attn_sublayer`): input RMSNorm -> Q/K/V projections
    /// (the fused Q+sigmoid-gate width when present, hadamard-fold hooks
    /// included via the gemm entry points) -> biases -> per-head QK-norm ->
    /// partial/full split-half rope -> GPU KV append -> paged flash
    /// attention -> sigmoid gate -> optional attn sub-norm -> o_proj.
    /// GQA mapping is BLOCK (head / heads_per_group) on both the CPU
    /// reference and the paged kernel.
    #[allow(clippy::too_many_arguments)]
    fn attn_sublayer_gpu(
        &self,
        layer: usize,
        attn_layer_idx: usize,
        hidden_dev: &Arc<Tensor<f32>>,
        m: usize,
        positions: &[u32],
        gpu_kv_cache: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Arc<Tensor<f32>> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let eps = cfg.layer_norm_eps;
        let theta = cfg.layer_rope_theta(layer);
        let prefix = format!("model.layers.{layer}");
        let stream = self.matmul.stream();
        let ha = self.hybrid_attn.borrow();
        let ha = ha.as_ref().expect("attn_sublayer_gpu: state");
        let has_q_gate = ha.q_cols[attn_layer_idx] == 2 * q_dim;

        // -- input RMSNorm ---------------------------------------------------
        let in_ln = self
            .norm_weights
            .get(&format!("{prefix}.input_layernorm.weight"))
            .expect("attn_sublayer_gpu: input_layernorm not pre-uploaded");
        let normed = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                hidden_dev.clone(),
                in_ln,
                m,
                h,
                self.h_pad,
                eps,
                &mut self.prefill_pre_attn_norm_scratch.borrow_mut(),
            )
            .expect("attn_sublayer_gpu: input RMSNorm failed");

        // -- projections ------------------------------------------------------
        let q_name = format!("{prefix}.self_attn.q_proj.weight");
        let k_name = format!("{prefix}.self_attn.k_proj.weight");
        let v_name = format!("{prefix}.self_attn.v_proj.weight");
        let o_name = format!("{prefix}.self_attn.o_proj.weight");
        let gemm = |a: &Arc<Tensor<f32>>, name: &str, slot: usize| -> Arc<Tensor<f32>> {
            if m == 1 {
                let a2: Arc<Tensor<f32>> = a
                    .clone()
                    .reshape(&[1, self.h_pad])
                    .expect("attn_sublayer_gpu: operand reshape")
                    .into();
                self.gemm_d2d(&a2, name, 1)
            } else {
                self.gemm_any_d2d_slot(a, name, m, slot)
            }
        };
        let bias_of = |w: &str| format!("{}.bias", w.strip_suffix(".weight").unwrap_or(w));

        // Q (fused with the sigmoid gate on qwen35) + K + V; biases BEFORE
        // qk-norm/rope, matching the CPU reference. The q bias rides the
        // split kernel (forward_quantized's semantics: the first q_dim
        // bias entries on the SPLIT q, no gate bias; zeros when the model
        // has no q bias -- real Bonsai models carry none).
        let (q_dev, gate_dev) = if has_q_gate {
            let qg = gemm(&normed, &q_name, SLOT_Q);
            let q_bias = self
                .qkv_biases
                .get(&bias_of(&q_name))
                .cloned()
                .unwrap_or_else(|| ha.q_bias_zeros.clone());
            let (q, g) = self
                .cutile_elementwise
                .qgate_split_device_scratch(
                    &qg,
                    &q_bias,
                    m,
                    n_heads,
                    head_dim,
                    &mut ha.qgate_q.borrow_mut(),
                    &mut ha.qgate_g.borrow_mut(),
                    stream,
                )
                .expect("attn_sublayer_gpu: qgate split failed");
            (q, Some(g))
        } else {
            let q = gemm(&normed, &q_name, SLOT_Q);
            (self.apply_qkv_bias(q, &bias_of(&q_name), SLOT_Q), None)
        };
        let k_dev = gemm(&normed, &k_name, SLOT_K);
        let k_dev = self.apply_qkv_bias(k_dev, &bias_of(&k_name), SLOT_K);
        let v_dev = gemm(&normed, &v_name, SLOT_V);
        let v_dev = self.apply_qkv_bias(v_dev, &bias_of(&v_name), SLOT_V);
        if std::env::var("TEMPURA_DN_DUMP").is_ok() {
            use std::io::Write;
            let pfx = format!("/tmp/attdmp_agpu_l{layer:03}_m{m}");
            let mut wr = |name: &str, d: &[f32]| {
                let mut f = std::fs::File::create(format!("{pfx}_{name}.bin")).unwrap();
                for &v in d {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            };
            let q_h = self.download_device_tensor(&q_dev);
            wr("q_prenorm", &q_h[..(m * q_dim).min(q_h.len())]);
            let k_h = self.download_device_tensor(&k_dev);
            wr("k_prenorm", &k_h[..(m * kv_dim).min(k_h.len())]);
        }

        // -- QK-norm (per-head RMSNorm over head_dim) -------------------------
        let head_norm = |x: Arc<Tensor<f32>>,
                         w_name: &str,
                         heads: usize,
                         scratch: &RefCell<RmsnormScratch>|
         -> Arc<Tensor<f32>> {
            let w = self
                .norm_weights
                .get(w_name)
                .unwrap_or_else(|| panic!("attn_sublayer_gpu: {w_name} missing"));
            let flat: Arc<Tensor<f32>> = x
                .reshape(&[x.size()])
                .expect("attn_sublayer_gpu: head-norm flatten")
                .into();
            self.cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    flat,
                    w,
                    m * heads,
                    head_dim,
                    head_dim,
                    eps,
                    &mut scratch.borrow_mut(),
                )
                .expect("attn_sublayer_gpu: head norm failed")
        };
        let q_dev = head_norm(
            q_dev,
            &format!("{prefix}.self_attn.q_norm.weight"),
            n_heads,
            &ha.qnorm,
        );
        let k_dev = head_norm(
            k_dev,
            &format!("{prefix}.self_attn.k_norm.weight"),
            n_kv_heads,
            &ha.knorm,
        );

        // -- rope (partial over the first rope_dim channels on qwen35) --------
        let rope_dim = cfg.rope_dim.unwrap_or(head_dim);
        let rope = |x: &Arc<Tensor<f32>>, heads: usize, scratch: &mut RopeScratch| -> Arc<Tensor<f32>> {
            if rope_dim < head_dim {
                self.cutile_rope
                    .forward_device_scratch_partial(
                        x,
                        positions,
                        m,
                        heads,
                        head_dim,
                        rope_dim,
                        theta,
                        scratch,
                        stream,
                    )
                    .expect("attn_sublayer_gpu: partial rope failed")
            } else {
                self.cutile_rope
                    .forward_device_scratch(x, positions, m, heads, head_dim, theta, scratch, stream)
                    .expect("attn_sublayer_gpu: rope failed")
            }
        };
        let q_flat: Arc<Tensor<f32>> = q_dev
            .reshape(&[q_dev.size()])
            .expect("attn_sublayer_gpu: q flatten")
            .into();
        let k_flat: Arc<Tensor<f32>> = k_dev
            .reshape(&[k_dev.size()])
            .expect("attn_sublayer_gpu: k flatten")
            .into();
        if std::env::var("TEMPURA_DN_DUMP").is_ok() {
            use std::io::Write;
            let pfx = format!("/tmp/attdmp_agpu_l{layer:03}_m{m}");
            let mut wr = |name: &str, d: &[f32]| {
                let mut f = std::fs::File::create(format!("{pfx}_{name}.bin")).unwrap();
                for &v in d {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            };
            let v_h = self.download_device_tensor(&v_dev);
            wr("v", &v_h[..(m * kv_dim).min(v_h.len())]);
            wr("q_postnorm", &self.download_device_tensor(&q_flat)[..(m * q_dim).min(q_flat.size())]);
            wr("k_postnorm", &self.download_device_tensor(&k_flat)[..(m * kv_dim).min(k_flat.size())]);
            if let Some(g) = &gate_dev {
                let g_h = self.download_device_tensor(g);
                wr("qgate", &g_h[..(m * q_dim).min(g_h.len())]);
            }
        }
        let q_rot = rope(&q_flat, n_heads, &mut ha.rope_q.borrow_mut());
        let k_rot = rope(&k_flat, n_kv_heads, &mut ha.rope_k.borrow_mut());
        if std::env::var("TEMPURA_DN_DUMP").is_ok() {
            use std::io::Write;
            let pfx = format!("/tmp/attdmp_agpu_l{layer:03}_m{m}");
            let mut wr = |name: &str, d: &[f32]| {
                let mut f = std::fs::File::create(format!("{pfx}_{name}.bin")).unwrap();
                for &v in d {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            };
            wr("q_rot", &self.download_device_tensor(&q_rot)[..(m * q_dim).min(q_rot.size())]);
            wr("k_rot", &self.download_device_tensor(&k_rot)[..(m * kv_dim).min(k_rot.size())]);
        }

        // -- KV append + paged attention --------------------------------------
        let slot = cfg.cache_layer_map()[layer].expect("attn_sublayer_gpu: cache slot");
        gpu_kv_cache
            .append_device_gpu_only(slot, &k_rot, &v_dev, m)
            .expect("attn_sublayer_gpu: KV append failed");
        let kv_len = gpu_kv_cache.seq_len() + m;
        let (views, block_table, kv_len_dev) = gpu_kv_cache
            .paged_attn_inputs(slot, head_dim, kv_len)
            .expect("attn_sublayer_gpu: paged_attn_inputs failed");
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        let attn_flat = match views {
            crate::cutile_kv_cache::PagedAttnViews::F32(k_pool, v_pool) => self
                .flash_attn
                .prefill_attention_device_paged(
                    &q_rot,
                    &k_pool,
                    &v_pool,
                    &block_table,
                    &kv_len_dev,
                    m,
                    kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    attn_scale,
                    stream,
                    &mut self.prefill_attn_scratch.borrow_mut(),
                    None,
                )
                .expect("attn_sublayer_gpu: paged attention failed"),
            _ => panic!("attn_sublayer_gpu: non-f32 KV pool on the hybrid path"),
        };

        // -- sigmoid gate (the per-head gate half of the fused Q projection) --
        let attn_out = match gate_dev {
            Some(g) => self
                .cutile_elementwise
                .sigmoid_mul_device_scratch(
                    &g,
                    &attn_flat,
                    m * q_dim,
                    &mut ha.sigmoid_out.borrow_mut(),
                    stream,
                )
                .expect("attn_sublayer_gpu: sigmoid gate failed"),
            None => attn_flat,
        };
        if std::env::var("TEMPURA_DN_DUMP").is_ok() {
            use std::io::Write;
            let pfx = format!("/tmp/attdmp_agpu_l{layer:03}_m{m}");
            let mut f = std::fs::File::create(format!("{pfx}_attnout.bin")).unwrap();
            for v in self.download_device_tensor(&attn_out) {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }

        // -- optional attn sub-norm, then pad for the o_proj GEMM -------------
        let sub_norm_name = format!("{prefix}.self_attn.attn_sub_norm.weight");
        let o_in = if self.norm_weights.contains_key(&sub_norm_name) {
            let padded = self.attn_out_to_oproj_device_m(&attn_out, q_dim, self.q_pad, m);
            let w = self.norm_weights.get(&sub_norm_name).unwrap();
            self.cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    padded,
                    w,
                    m,
                    q_dim,
                    self.q_pad,
                    eps,
                    &mut self.prefill_attn_post_norm_scratch.borrow_mut(),
                )
                .expect("attn_sublayer_gpu: attn sub-norm failed")
        } else {
            self.attn_out_to_oproj_device_m(&attn_out, q_dim, self.q_pad, m)
        };

        // -- o_proj ------------------------------------------------------------
        if m == 1 {
            self.gemm_d2d(&o_in, &o_name, 1)
        } else {
            self.gemm_any_d2d_slot(&o_in, &o_name, m, SLOT_O)
        }
    }

    /// Hybrid forward with a DEVICE-RESIDENT residual stream (2026-11-30e,
    /// the recorded lever from the gdn-kernel round's wash analysis): the
    /// embeddings upload ONCE per forward, `hidden` never leaves the GPU
    /// across the layer loop, and every residual add runs on device.  The
    /// only host crossings left are the 8 host-bridged attention sublayers
    /// (D2H+H2D each, until the GPU attention port) and the final single-row
    /// download.  GDN layers run fully on device (gdn_sublayer_gpu); the
    /// FFN's down_proj result is added on device -- the per-layer download
    /// that dominated the bus traffic is gone.
    ///
    /// TEMPURA_HOST_RESIDUAL=1 bisects to the old host-resident structure;
    /// TEMPURA_NO_GDN_GPU=1 bridges the GDN sublayers back to the host
    /// (hidden still crosses D2H/H2D at those layers, via the compact
    /// download/upload helpers).
    pub fn forward_hybrid(
        &self,
        position: usize,
        token_ids: &[u32],
        qw: &QuantizedWeights,
        session: &mut crate::session::InferenceSession,
        gpu_kv_cache: &mut crate::cutile_kv_cache::CutileKvCache,
    ) -> Vec<f32> {
        use crate::deltanet_host::{attn_sublayer, gdn_sublayer};

        if std::env::var("TEMPURA_HOST_RESIDUAL").is_ok() {
            return self.forward_hybrid_host_residual(position, token_ids, qw, session);
        }

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let seq_len = token_ids.len();
        let stream = self.matmul.stream();
        assert!(self.is_hybrid, "forward_hybrid on a non-hybrid model");
        assert_eq!(
            cfg.n_experts, 0,
            "forward_hybrid: MoE hybrids unsupported (v1)"
        );
        assert_eq!(
            cfg.hidden_act,
            crate::config::HiddenAct::SiluGate,
            "forward_hybrid: non-SiluGate FFN unsupported (v1)"
        );

        let positions: Vec<u32> = (position..position + seq_len)
            .map(|p| p as u32)
            .collect();

        // -- embeddings (host; the latent table inverse runs inside) --------
        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            qw.embed_token(tok, h, &mut hidden[t * h..(t + 1) * h]);
        }
        if cfg.embedding_scale {
            let scale = (h as f32).sqrt();
            for v in &mut hidden {
                *v *= scale;
            }
        }

        // New session: zero the GPU GDN states (once per forward -- a
        // per-layer reset would wipe earlier layers' rolls).
        if position == 0 {
            if let Some(g) = self.gdn.borrow_mut().as_mut() {
                g.reset(stream);
            }
            // Fresh sequence: drop the wrapper-level GPU KV run (the
            // standard forward's reset -- without it every chunk after
            // the first attends to the previous chunk's tokens).
            gpu_kv_cache.reset();
        }

        // The residual stream: device-resident [seq_len, h_pad] for the
        // whole layer loop.  ONE upload per forward.
        let mut hidden_dev = self.to_device_flat_padded(&hidden, seq_len, h, self.h_pad);
        let hidden_host_dump = |hd: &Arc<Tensor<f32>>| -> Vec<f32> {
            self.download_rows_compact(hd, seq_len, h)
        };

        let mut dn_layer_idx = 0usize;
        let mut attn_layer_idx = 0usize;
        for layer in 0..cfg.num_layers {
            let kind = cfg.layer_kinds.as_ref().unwrap()[layer];
            let prefix = format!("model.layers.{layer}");
            if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
                use std::io::Write;
                let host = hidden_host_dump(&hidden_dev);
                let path = format!("/tmp/tempura_hybrid_layer{layer:03}.bin");
                let mut f = std::fs::File::create(&path).unwrap();
                for &v in &host[..seq_len * h] {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }

            // -- sublayer -> device residual add --------------------------------
            let sub_dev: Arc<Tensor<f32>> = match kind {
                crate::config::LayerKind::DeltaNet => {
                    let sub = if self.gdn.borrow().is_some() {
                        self.gdn_sublayer_gpu(
                            layer,
                            dn_layer_idx,
                            &hidden_dev,
                            seq_len,
                            position,
                        )
                    } else {
                        // TEMPURA_NO_GDN_GPU host bridge: the residual rows
                        // cross D2H, run the validated CPU op sequence, and
                        // the sublayer output crosses back H2D.
                        let hidden_host = self.download_rows_compact(&hidden_dev, seq_len, h);
                        let mut sub_out = vec![0.0f32; seq_len * h];
                        let dn_state = session
                            .deltanet_state
                            .as_mut()
                            .expect("forward_hybrid: session missing DeltaNet state");
                        gdn_sublayer(
                            qw,
                            cfg,
                            layer,
                            dn_layer_idx,
                            &hidden_host,
                            seq_len,
                            dn_state,
                            &mut sub_out,
                        );
                        // Compact upload; the residual add below pads once.
                        self.to_device_flat_padded(&sub_out, seq_len, h, h)
                    };
                    dn_layer_idx += 1;
                    sub
                }
                crate::config::LayerKind::Attention => {
                    // GPU attention when the weight set uploaded
                    // (TEMPURA_NO_ATTN_GPU=1 bisects to the host bridge --
                    // the session CPU KV cache arm).
                    let sub = if self.hybrid_attn.borrow().is_some() {
                        self.attn_sublayer_gpu(
                            layer,
                            attn_layer_idx,
                            &hidden_dev,
                            seq_len,
                            &positions,
                            gpu_kv_cache,
                        )
                    } else {
                        let hidden_host = self.download_rows_compact(&hidden_dev, seq_len, h);
                        let mut sub_out = vec![0.0f32; seq_len * h];
                        attn_sublayer(
                            qw,
                            cfg,
                            layer,
                            &hidden_host,
                            seq_len,
                            &positions,
                            session,
                            &mut sub_out,
                        );
                        // Compact upload; the residual add below pads once.
                        self.to_device_flat_padded(&sub_out, seq_len, h, h)
                    };
                    attn_layer_idx += 1;
                    sub
                }
            };
            let sub_pad =
                self.pad_rows_device(&sub_dev, h, self.h_pad, seq_len, &self.hybrid_h_pad_scratch);
            hidden_dev = self.add_device_scratch(
                &hidden_dev,
                &sub_pad,
                seq_len * self.h_pad,
                &mut self.hybrid_resid_add_scratch.borrow_mut(),
            );
            if std::env::var("TEMPURA_TRACE_CMP").is_ok() {
                let host = hidden_host_dump(&hidden_dev);
                let h2: f64 = host.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                eprintln!(
                    "[TT] L{layer:<3} kind={kind:?} post-sublayer n={seq_len} hidden_norm={:.6} first4={:?}",
                    h2.sqrt(),
                    &host[..4.min(h)]
                );
            }

            // -- FFN on the GPU (down_proj result added ON DEVICE) ------------
            let post_ln_w_dev = self
                .norm_weights
                .get(&format!("{prefix}.post_attention_layernorm.weight"))
                .expect("forward_hybrid: post_attention_layernorm weight not pre-uploaded");
            let normed2_dev = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    hidden_dev.clone(),
                    post_ln_w_dev,
                    seq_len,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                    &mut self.prefill_post_attn_norm_scratch.borrow_mut(),
                )
                .expect("forward_hybrid: post-attention RMSNorm failed");

            // ALWAYS gemm_any_d2d_slot: the Q2 weights live in
            // device_weights_q2 -- gemm_d2d's f32-only lookup silently
            // returns zeros for them at m=1 (and main's validated m=1
            // oxide GEMV is the fast decode route anyway).
            let ffn_gemm = |a: &Arc<Tensor<f32>>, name: &str, slot: usize| -> Arc<Tensor<f32>> {
                let out = self.gemm_any_d2d_slot(a, name, seq_len, slot);
                // Flatten rank-2 [m, n] (the f32/mxfp4 prefill paths) to
                // [m*n]: the silu_mul / pad_rows consumers are rank-1 (the
                // sigmoid_mul discipline, a1bb674).
                let len = out.size();
                out.reshape(&[len])
                    .expect("forward_hybrid: ffn output flatten")
                    .into()
            };
            if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                use std::io::Write;
                let mut wr = |name: &str, d: &[f32]| {
                    let mut f = std::fs::File::create(format!("/tmp/ffndmp_gpu_{name}.bin")).unwrap();
                    for &v in d { f.write_all(&v.to_le_bytes()).unwrap(); }
                };
                let n2 = self.download_rows_compact(&normed2_dev, seq_len, h);
                wr("normed2", &n2);
            }
            let gate_dev =
                ffn_gemm(&normed2_dev, &format!("{prefix}.mlp.gate_proj.weight"), SLOT_GATE);
            let up_dev =
                ffn_gemm(&normed2_dev, &format!("{prefix}.mlp.up_proj.weight"), SLOT_UP);
            if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                use std::io::Write;
                let mut wr = |name: &str, d: &[f32]| {
                    let mut f = std::fs::File::create(format!("/tmp/ffndmp_gpu_{name}.bin")).unwrap();
                    for &v in d { f.write_all(&v.to_le_bytes()).unwrap(); }
                };
                let g_h = self.download_device_tensor(&gate_dev);
                let g_flat: Vec<f32> = g_h.iter().take(seq_len * cfg.intermediate_size).copied().collect();
                wr("gate", &g_flat);
                let u_h = self.download_device_tensor(&up_dev);
                let u_flat: Vec<f32> = u_h.iter().take(seq_len * cfg.intermediate_size).copied().collect();
                wr("up", &u_flat);
            }
            let silu_dev = self
                .cutile_elementwise
                .silu_mul_device_scratch(
                    &gate_dev,
                    &up_dev,
                    seq_len,
                    cfg.intermediate_size,
                    &mut self.prefill_silu_scratch.borrow_mut(),
                    stream,
                )
                .expect("forward_hybrid: GPU SiLU-mul failed");
            // Pad [m, inter] -> [m, inter_pad] for the f32 down GEMM
            // (free reshape when inter is a power of two).
            let silu_padded = self.pad_rows_device(
                &silu_dev,
                cfg.intermediate_size,
                self.inter_pad,
                seq_len,
                &self.down_pad_scratch,
            );
            let down_dev = self.gemm_any_d2d_slot(
                &silu_padded,
                &format!("{prefix}.mlp.down_proj.weight"),
                seq_len,
                SLOT_DOWN,
            );
            if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                use std::io::Write;
                let mut wr = |name: &str, d: &[f32]| {
                    let mut f = std::fs::File::create(format!("/tmp/ffndmp_gpu_{name}.bin")).unwrap();
                    for &v in d { f.write_all(&v.to_le_bytes()).unwrap(); }
                };
                let d_h = self.download_rows_compact(&down_dev, seq_len, h);
                wr("down", &d_h);
            }

            // -- residual add (DEVICE) -----------------------------------------
            let down_pad = self.pad_rows_device(
                &down_dev,
                h,
                self.h_pad,
                seq_len,
                &self.hybrid_h_pad_scratch,
            );
            hidden_dev = self.add_device_scratch(
                &hidden_dev,
                &down_pad,
                seq_len * self.h_pad,
                &mut self.hybrid_resid_add_scratch.borrow_mut(),
            );
            if std::env::var("TEMPURA_TRACE_CMP").is_ok() {
                let host = hidden_host_dump(&hidden_dev);
                let h2: f64 = host.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                eprintln!(
                    "[TT] L{layer:<3} post-ffn hidden_norm={:.6} first4={:?}",
                    h2.sqrt(),
                    &host[..4.min(h)]
                );
            }
        }

        // Advance the session KV counter (the host-bridged attention arm
        // appends at the CURRENT seq_len offset; append_kv does not bump it
        // -- the 2026-11-30 round-3 bug).
        session.cache.advance(seq_len);

        // -- final norm + lm_head (GPU) on the LAST row ------------------------
        let last = self.download_last_row_compact(&hidden_dev, seq_len, h);
        if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
            use std::io::Write;
            let mut f = std::fs::File::create("/tmp/tempura_hybrid_final_normed_pre.bin").unwrap();
            for &v in &last {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let last_dev = self.to_device_flat_padded(&last, 1, h, self.h_pad);
        let final_w_dev = self
            .norm_weights
            .get("model.norm.weight")
            .expect("forward_hybrid: model.norm weight not pre-uploaded");
        let normed_last = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                last_dev,
                final_w_dev,
                1,
                h,
                self.h_pad,
                cfg.layer_norm_eps,
                &mut self.final_norm_scratch.borrow_mut(),
            )
            .expect("forward_hybrid: final RMSNorm failed");
        // Flatten [1, h_pad] -> [h_pad]: the GEMM consumes rank-1/rank-2
        // via the reshape below (the m=1 GEMV misread lesson, see the
        // host_residual twin).
        let normed_last: Arc<Tensor<f32>> = normed_last
            .clone()
            .reshape(&[self.h_pad])
            .expect("forward_hybrid: final-norm flatten")
            .into();
        let logits_dev = {
            // gemm_any_d2d_slot (NOT gemm_d2d): the 27B's lm_head is a REAL
            // Q2_0 output.weight (the 4B's is tied -> f32) -- gemm_d2d's
            // f32-only lookup silently zeroes it. Same class as the FFN
            // m=1 fix; hd_prepare rides gemm_any's top.
            self.gemm_any_d2d_slot(&normed_last, "lm_head.weight", 1, SLOT_LOGITS)
        };
        if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
            use std::io::Write;
            let normed_host = self.download_device_tensor(&normed_last);
            let mut f = std::fs::File::create("/tmp/tempura_hybrid_final_normed.bin").unwrap();
            for i in 0..h {
                f.write_all(&normed_host[i].to_le_bytes()).unwrap();
            }
            let logits_dbg = self.download_logits(&logits_dev);
            let mut f = std::fs::File::create("/tmp/tempura_hybrid_logits.bin").unwrap();
            for &v in &logits_dbg {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        self.download_logits(&logits_dev)
    }

    /// The pre-2026-11-30e structure: the residual stream lives on the HOST,
    /// every layer pays H2D+D2H (the GDN arm's sub_out download, the FFN's
    /// down_proj download for the host residual add).  Kept as the
    /// TEMPURA_HOST_RESIDUAL=1 bisect for the device-resident path below.
    #[allow(clippy::too_many_arguments)]
    fn forward_hybrid_host_residual(
        &self,
        position: usize,
        token_ids: &[u32],
        qw: &QuantizedWeights,
        session: &mut crate::session::InferenceSession,
    ) -> Vec<f32> {
        use crate::deltanet_host::{attn_sublayer, gdn_sublayer};

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let seq_len = token_ids.len();
        let stream = self.matmul.stream();
        assert!(
            self.is_hybrid,
            "forward_hybrid on a non-hybrid model"
        );
        assert_eq!(
            cfg.n_experts, 0,
            "forward_hybrid: MoE hybrids unsupported (v1)"
        );
        assert_eq!(
            cfg.hidden_act,
            crate::config::HiddenAct::SiluGate,
            "forward_hybrid: non-SiluGate FFN unsupported (v1)"
        );

        let positions: Vec<u32> = (position..position + seq_len)
            .map(|p| p as u32)
            .collect();

        // -- embeddings (host; the latent table inverse runs inside) --------
        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            qw.embed_token(tok, h, &mut hidden[t * h..(t + 1) * h]);
        }
        if cfg.embedding_scale {
            let scale = (h as f32).sqrt();
            for v in &mut hidden {
                *v *= scale;
            }
        }

        // New session: zero the GPU GDN states (once per forward -- a
        // per-layer reset would wipe earlier layers' rolls).
        if position == 0 {
            if let Some(g) = self.gdn.borrow_mut().as_mut() {
                g.reset(stream);
            }
        }

        let mut dn_layer_idx = 0usize;
        for layer in 0..cfg.num_layers {
            let kind = cfg.layer_kinds.as_ref().unwrap()[layer];
            let prefix = format!("model.layers.{layer}");
            if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
                use std::io::Write;
                let path = format!("/tmp/tempura_hybrid_layer{layer:03}.bin");
                let mut f = std::fs::File::create(&path).unwrap();
                for &v in &hidden[..seq_len * h] {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }

            // -- sublayer (attention host-bridged; GDN on the GPU when the
            //    weight set uploaded, host bridge otherwise) ---------------
            let mut sub_out = vec![0.0f32; seq_len * h];
            match kind {
                crate::config::LayerKind::DeltaNet => {
                    let gpu_gdn = self.gdn.borrow().is_some();
                    if gpu_gdn {
                        let hidden_dev =
                            self.to_device_flat_padded(&hidden, seq_len, h, self.h_pad);
                        let sub_dev = self.gdn_sublayer_gpu(
                            layer,
                            dn_layer_idx,
                            &hidden_dev,
                            seq_len,
                            position,
                        );
                        let sub_host = self.download_device_tensor(&sub_dev);
                        assert_eq!(
                            sub_host.len(),
                            seq_len * h,
                            "forward_hybrid: gdn_sublayer_gpu out"
                        );
                        sub_out.copy_from_slice(&sub_host);
                    } else {
                        let dn_state = session
                            .deltanet_state
                            .as_mut()
                            .expect("forward_hybrid: session missing DeltaNet state");
                        gdn_sublayer(
                            qw,
                            cfg,
                            layer,
                            dn_layer_idx,
                            &hidden,
                            seq_len,
                            dn_state,
                            &mut sub_out,
                        );
                    }
                    dn_layer_idx += 1;
                }
                crate::config::LayerKind::Attention => {
                    attn_sublayer(qw, cfg, layer, &hidden, seq_len, &positions, session, &mut sub_out);
                }
            }
            for i in 0..seq_len * h {
                hidden[i] += sub_out[i];
            }
            if std::env::var("TEMPURA_TRACE_CMP").is_ok() {
                let s2: f64 = sub_out.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                let h2: f64 = hidden.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                eprintln!(
                    "[TT] L{layer:<3} kind={kind:?} post-sublayer n={seq_len} sub_norm={:.6} hidden_norm={:.6} first4={:?}",
                    s2.sqrt(),
                    h2.sqrt(),
                    &hidden[..4.min(h)]
                );
            }

            // -- FFN on the GPU ------------------------------------------------
            // (rank-1 upload: rmsnorm_fused consumes flat [m * h_pad])
            let hidden_dev = self.to_device_flat_padded(&hidden, seq_len, h, self.h_pad);
            let post_ln_w_dev = self
                .norm_weights
                .get(&format!("{prefix}.post_attention_layernorm.weight"))
                .expect("forward_hybrid: post_attention_layernorm weight not pre-uploaded");
            let normed2_dev = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    hidden_dev.clone(),
                    post_ln_w_dev,
                    seq_len,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                    &mut self.prefill_post_attn_norm_scratch.borrow_mut(),
                )
                .expect("forward_hybrid: post-attention RMSNorm failed");

            // All FFN GEMMs route through gemm_any_d2d_slot: with the native
            // Q2_0 upload active the Bonsai FFN/lm_head weights live in
            // device_weights_q2 (the m=1 oxide GEMV + the m>1 rows kernel;
            // per-row bit-identical). The f32 bisect route
            // (TEMPURA_NO_Q2_GPU=1) falls through to the exact f32 paths.
            let ffn_gemm = |a: &Arc<Tensor<f32>>, name: &str| -> Arc<Tensor<f32>> {
                self.gemm_any_d2d_slot(a, name, seq_len, SLOT_GATE)
            };
            if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                use std::io::Write;
                let mut wr = |name: &str, d: &[f32]| {
                    let mut f = std::fs::File::create(format!("/tmp/ffndmp_gpu_{name}.bin")).unwrap();
                    for &v in d { f.write_all(&v.to_le_bytes()).unwrap(); }
                };
                let n2 = self.download_device_tensor(&normed2_dev);
                let flat: Vec<f32> = (0..seq_len)
                    .flat_map(|r| n2[r * self.h_pad..r * self.h_pad + h].iter().copied())
                    .collect();
                wr("normed2", &flat);
            }
            let gate_dev = ffn_gemm(&normed2_dev, &format!("{prefix}.mlp.gate_proj.weight"));
            let up_dev = ffn_gemm(&normed2_dev, &format!("{prefix}.mlp.up_proj.weight"));
            if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                use std::io::Write;
                let mut wr = |name: &str, d: &[f32]| {
                    let mut f = std::fs::File::create(format!("/tmp/ffndmp_gpu_{name}.bin")).unwrap();
                    for &v in d { f.write_all(&v.to_le_bytes()).unwrap(); }
                };
                let g_h = self.download_device_tensor(&gate_dev);
                let g_flat: Vec<f32> = g_h.iter().take(seq_len * inter).copied().collect();
                wr("gate", &g_flat);
                let u_h = self.download_device_tensor(&up_dev);
                let u_flat: Vec<f32> = u_h.iter().take(seq_len * inter).copied().collect();
                wr("up", &u_flat);
            }
            let silu_dev = self
                .cutile_elementwise
                .silu_mul_device_scratch(
                    &gate_dev,
                    &up_dev,
                    seq_len,
                    inter,
                    &mut self.prefill_silu_scratch.borrow_mut(),
                    stream,
                )
                .expect("forward_hybrid: GPU SiLU-mul failed");
            // Pad [m, inter] -> [m, inter_pad] for the f32 down GEMM
            // (free reshape when inter is a power of two).
            let silu_padded =
                self.pad_rows_device(&silu_dev, inter, self.inter_pad, seq_len, &self.down_pad_scratch);
            let down_dev = self.gemm_any_d2d_slot(
                &silu_padded,
                &format!("{prefix}.mlp.down_proj.weight"),
                seq_len,
                SLOT_DOWN,
            );

            // -- residual add (host) ------------------------------------------
            let down_host = self.download_device_tensor(&down_dev);
            if std::env::var("TEMPURA_DN_DUMP").is_ok() && layer == 0 {
                use std::io::Write;
                let mut wr = |name: &str, d: &[f32]| {
                    let mut f = std::fs::File::create(format!("/tmp/ffndmp_gpu_{name}.bin")).unwrap();
                    for &v in d { f.write_all(&v.to_le_bytes()).unwrap(); }
                };
                let d_flat: Vec<f32> = down_host.iter().take(seq_len * h).copied().collect();
                wr("down", &d_flat);
            }
            assert_eq!(down_host.len(), seq_len * h, "forward_hybrid: down_proj");
            for i in 0..seq_len * h {
                hidden[i] += down_host[i];
            }
            if std::env::var("TEMPURA_TRACE_CMP").is_ok() {
                let h2: f64 = hidden.iter().map(|v| (*v as f64) * (*v as f64)).sum();
                eprintln!(
                    "[TT] L{layer:<3} post-ffn hidden_norm={:.6} first4={:?}",
                    h2.sqrt(),
                    &hidden[..4.min(h)]
                );
            }
        }

        if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
            use std::io::Write;
            static FWD_IDX: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            let fi = FWD_IDX.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some(ref mut dn) = session.deltanet_state {
                for idx in 0..dn.state_count() {
                    let st = dn.state_mut(idx);
                    let path = format!("/tmp/tempura_hybrid_dn_f{fi:03}_l{idx:03}.bin");
                    let mut f = std::fs::File::create(&path).unwrap();
                    for v in st.iter() {
                        f.write_all(&v.to_le_bytes()).unwrap();
                    }
                }
            }
        }

        // Advance the session KV counter (append_kv writes at the CURRENT
        // seq_len offset but does NOT bump it -- forward_quantized's twin
        // call; without this every decode step attends to only itself,
        // kv_len = 0 + 1, found via the Bonsai m=1 hunt, 2026-11-30).
        session.cache.advance(seq_len);

        // -- final norm + lm_head (GPU) on the LAST row ------------------------
        let mut last = vec![0.0f32; h];
        last.copy_from_slice(&hidden[(seq_len - 1) * h..seq_len * h]);
        if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
            use std::io::Write;
            let mut f = std::fs::File::create("/tmp/tempura_hybrid_final_normed_pre.bin").unwrap();
            for &v in &last {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let last_dev = self.to_device_flat_padded(&last, 1, h, self.h_pad);
        let final_w_dev = self
            .norm_weights
            .get("model.norm.weight")
            .expect("forward_hybrid: model.norm weight not pre-uploaded");
        let normed_last = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                last_dev,
                final_w_dev,
                1,
                h,
                self.h_pad,
                cfg.layer_norm_eps,
                &mut self.final_norm_scratch.borrow_mut(),
            )
            .expect("forward_hybrid: final RMSNorm failed");
        // Flatten [1, h_pad] -> [h_pad]: the m=1 f32 GEMV consumes rank-1
        // decode activations (found via the Bonsai 4B probe: final normed
        // rows matched the CPU bit-close while the lm_head logits
        // decorrelated -- the rank-2 operand is misread in the GEMV).
        let normed_last: Arc<Tensor<f32>> = normed_last
            .clone()
            .reshape(&[self.h_pad])
            .expect("forward_hybrid: final-norm flatten")
            .into();
        // The lm_head routes through gemm_any_d2d_slot like the FFN: the
        // native Q2_0 lm_head (Bonsai) dispatches the m=1 oxide GEMV on the
        // packed weights; the f32 route keeps the prefill-class GEMM
        // (gemm_d2d_slot's m=1 coalesced GEMV was the standing decode
        // suspect -- the Bonsai 4B probe, 2026-11-29).
        let logits_dev = {
            let r = self.gemm_any_d2d_slot(&normed_last, "lm_head.weight", 1, SLOT_LOGITS);
            if std::env::var("TEMPURA_DEBUG_GEMV").is_ok() {
                eprintln!("[gemv] lm_head RESULT size={} shape={:?}", r.size(), r.shape());
            }
            r
        };
        if std::env::var("TEMPURA_DUMP_LAYERS").is_ok() {
            use std::io::Write;
            let normed_host = self.download_device_tensor(&normed_last);
            let mut f = std::fs::File::create("/tmp/tempura_hybrid_final_normed.bin").unwrap();
            for i in 0..h {
                // normed_last is [1, h_pad] -- strip the pad tail.
                f.write_all(&normed_host[i].to_le_bytes()).unwrap();
            }
            let logits_dbg = self.download_logits(&logits_dev);
            let mut f = std::fs::File::create("/tmp/tempura_hybrid_logits.bin").unwrap();
            for &v in &logits_dbg {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        self.download_logits(&logits_dev)
    }


    /// PLE GEMMs bypass the decode slot pool: their n (ple_total / ple)
    /// does not match any slot's design capacity, and the f32
    /// coalesced-into path requires an EXACTLY [n] out tensor -- a shared
    /// slot drains on every failed submit (found on the E2B decode path:
    /// per_layer_model_proj n=8960 vs SLOT_GATE 12288). m>1 never touches
    /// the slot pool (mmq/nograph or the allocating tiled GEMM).


    pub fn forward(
        &self,
        position: usize,
        token_ids: &[u32],
        qweights: &QuantizedWeights,
        gpu_kv_cache: &mut CutileKvCache,
    ) -> Vec<f32> {
        assert!(
            !self.is_hybrid,
            "hybrid models must route through forward_hybrid (host-bridged layers)"
        );
        let cfg = &self.config;
        // Gemma-4: dedicated per-layer-shaped path (dual head dims, SWA
        // windows, KV-shared layers, PLE, partial rope). No CUDA graphs,
        // no oxide decode-attn, no batch fast paths in v1 -- eager
        // device-to-device, decode included (m=1 runs the same loop).
        if cfg.gemma4.is_some() {
            return self.forward_gemma4(position, token_ids, qweights, gpu_kv_cache);
        }
        // MLA (deepseek2): dedicated latent-attention path (see
        // forward_mla). Eager only -- no CUDA graphs, no oxide
        // decode-attn, no batch fast paths in v1.
        if cfg.mla.is_some() {
            return self.forward_mla(position, token_ids, qweights, gpu_kv_cache);
        }
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let seq_len = token_ids.len();
        let q_dim = n_heads * head_dim;
        let inter = cfg.intermediate_size;

        // Reset the GPU KV cache when starting a new sequence (position=0).
        // The shared KV cache accumulates across sessions otherwise.
        if position == 0 {
            gpu_kv_cache.reset();
            *self.cached_decode_graph.borrow_mut() = None;
        }

        // -- 1. Embedding lookup (CPU) -----------------------------------------
        let embed = qweights
            .get_f32("model.embed_tokens.weight")
            .expect("model.embed_tokens.weight not found");
        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in token_ids.iter().enumerate() {
            hidden[t * h..(t + 1) * h]
                .copy_from_slice(&embed[tok as usize * h..(tok as usize + 1) * h]);
        }
        if cfg.embedding_scale {
            let scale = (h as f32).sqrt();
            for v in &mut hidden {
                *v *= scale;
            }
        }

        let positions: Vec<u32> = (position..position + seq_len).map(|p| p as u32).collect();

        // Pre-build weight name strings to avoid allocations in the hot loop.
        #[allow(clippy::type_complexity)]
        let layer_names: Vec<(
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
        )> = (0..cfg.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                )
            })
            .collect();

        // -- 2. CUDA graph dispatch (decode + GPU KV cache) ---------------------
        // For single-token decode with an active GPU KV cache and power-of-2 model
        // dimensions (no D->H sync needed inside the layer loop), capture the
        // forward pass into a CUDA graph and replay it.  This replaces ~200
        // individual `cuLaunchKernel` submissions with one `cuGraphLaunch`.
        //
        // The D->D padding for inter_pad != inter is now GPU-only (pre-zeroed scratch
        // + async D->D copy), so the layer loop itself has no D->H syncs regardless.
        // However the CUDA graph path requires all cuTile JIT variants to be
        // pre-compiled before capture begins; for non-power-of-2 N (e.g. vocab=32000)
        // some variants may not be warmed up, causing "not permitted during capture"
        // errors.  Until warmup covers all shapes, restrict to power-of-2 inter models.
        //
        // Preconditions:
        //   * seq_len == 1 -- decode mode
        //   * gpu_kv_cache.has_device_kv() -- GPU flash-attention is active
        //   * !cfg.use_alibi -- RoPE path
        //   * oxide_decode_attn present -- the captured attention must read
        //     kv_len from device memory; the cuTile flash-attn fallback takes
        //     kv_len as a host launch scalar which the graph would bake at
        //     capture and replay stale
        //   * position < rope table_max_pos -- the captured RoPE gathers the
        //     cos/sin row by device-side position; beyond the table the graph
        //     would clamp to the last row (wrong rotation)
        // inter_pad/h_pad: padding is handled via D->D copy (capturable).
        // cuTile GEMV uses async_on (capture-compatible); warmup covers all needed
        // shapes, so no JIT compilation happens inside capture.
        // TEMPURA_FORCE_PREFILL_M1=1: bisect switch that routes a single-token
        // forward through the prefill loop (prefill GEMMs + the prefill
        // attention path) instead of the decode path -- used with
        // TEMPURA_DEBUG_NAN to diff per-op bits_sums between two m=1 runs
        // (decode bug hunting).
        // TEMPURA_DEBUG_NAN prints the gate values here when set.
        if seq_len == 1
            && gpu_kv_cache.has_device_kv()
            && !cfg.use_alibi
            && std::env::var("TEMPURA_FORCE_PREFILL_M1").as_deref() != Ok("1")
        {
            if self.oxide_decode_attn.is_some() && position < self.cutile_rope.table_max_pos() {
                // The host KV mirror may be stale; we only rebuild it when transitioning
                // to the CPU fallback path, which does not apply here.
                let logits_arc = self.forward_decode_with_graph(&hidden, &positions, gpu_kv_cache);
                return self.download_logits(&logits_arc);
            }
            // Graph-capture correctness gate failed: run the same decode inner
            // WITHOUT a graph.  The cuTile flash-attn gets a fresh host kv_len
            // every call and the standard RoPE path handles any position, so
            // both cases stay correct -- just slower.
            return self.forward_decode_nogpu(&hidden, &positions, gpu_kv_cache);
        }

        // -- 3. Layer loop (prefill or CPU-attention fallback) -----------------
        // On-device prefill attention: seq_len > 1, GPU KV cache active with
        // room for the whole chunk, and the TEMPURA_NO_GPU_ATTN=1 bisect
        // switch off.  Replaces the host-staged prefill attention (Q D->H,
        // K/V from the host mirror, ~n_heads+2*n_kv_heads H2D + n_heads D2H
        // + a full stream sync per layer) with 5 async device kernels.
        let prefill_device_attn = seq_len > 1
            // Non-pow2 head dims (Phi-3.5: 96): the gather/flash/scatter chain
            // partitions by [*, D] which must be pow2 -- fall back to the
            // host-staged forward_batched path, which zero-pads the head dim
            // (exact) before the same flash kernel.
            && head_dim.is_power_of_two()
            && gpu_kv_cache.can_append_device(seq_len)
            && std::env::var("TEMPURA_NO_GPU_ATTN").as_deref() != Ok("1");

        // True when THIS call will read the host KV mirror (CPU GQA fallback
        // or host-staged prefill attention).  Decode with device KV exited
        // above, so the remaining device-attention case is prefill above.
        let needs_host_attn =
            !(prefill_device_attn || (seq_len == 1 && gpu_kv_cache.has_device_kv()));

        // Sync the host KV mirror if it was skipped during prior GPU-only
        // decode/prefill steps and we are about to fall back to host
        // attention.  This covers both the GPU-decode -> long-context CPU
        // fallback transition AND prefill chunks that exceed the GPU cache
        // capacity after GPU-only appends (without this sync the host mirror
        // would be missing the GPU-only region).
        if gpu_kv_cache.is_host_stale() && needs_host_attn {
            gpu_kv_cache
                .sync_host_from_device(gpu_kv_cache.seq_len())
                .expect("CutileGpuModel: host KV mirror sync failed");
        }

        // Upload hidden once before the loop.  It stays on device via add_device
        // across all layers; no per-layer re-upload is needed.
        let mut hidden_dev = self.to_device_flat_padded(&hidden, seq_len, h, self.h_pad);

        // -- Prefill CUDA graph dispatch ----------------------------------------
        // The layer loop (~800 kernel launches for 32 layers, ~0.6ms of host
        // dispatch per chunk) is captured into a CUDA graph on the SECOND call
        // with the same (seq_len, positions) key and replayed on subsequent
        // calls. The first call runs eagerly (all scratch buffers get
        // allocated/grown). TEMPURA_NO_PREFILL_GRAPH=1 bisects to eager.
        // The final norm + lm_head stay OUTSIDE the graph (their download
        // is not capture-safe).
        let prefill_graph_eligible = seq_len > 1
            && seq_len % 16 == 0 // m_pad == m: no trim alloc during capture
            && !cfg.use_alibi
            && !self.debug_nan_trace
            && prefill_device_attn
            && gpu_kv_cache.has_device_kv()
            // cuda-oxide v0.5.0 (2026-11-08): the prefill graph is DISABLED
            // by default. v0.5.0 moved every Allocation::drop free onto a
            // background retirement thread with a new access-lease lifetime
            // protocol; a deferred free failing ("Virtual address does not
            // refer to an active allocation") poisons the context via the
            // sticky check_err and kills a launch inside the capture with a
            // moving-target DriverError(1). Eager prefill runs at full
            // speed (7585 tok/s pp128 -- the graph was worth ~2%). The
            // quiesce before begin_capture is retained; it is necessary but
            // not sufficient. Re-enable only after auditing every tensor
            // lifetime against the v0.5.0 lease protocol. TEMPURA_PREFILL_GRAPH=1
            // opts back in.
            && std::env::var("TEMPURA_PREFILL_GRAPH").as_deref() == Ok("1")
            && std::env::var("TEMPURA_NO_PREFILL_GRAPH").as_deref() != Ok("1");

        let mut skip_layer_loop = false;
        let mut prefill_capturing = false;

        if prefill_graph_eligible {
            let stream = self.matmul.stream();
            let cu_stream = stream.cu_stream();
            let key = (seq_len, positions.clone());
            let mut graph_cache = self.cached_prefill_graph.borrow_mut();

            // REPLAY: graph exists and key matches -> launch, skip the loop.
            let replay = graph_cache
                .as_ref()
                .is_some_and(|pg| pg.seq_len == key.0 && pg.positions == key.1);
            if replay {
                let pg = graph_cache.as_ref().unwrap();
                unsafe {
                    cuda_core::sys::cuGraphLaunch(pg.cu_exec, cu_stream);
                }
                drop(graph_cache);
                unsafe {
                    stream
                        .synchronize()
                        .expect("prefill graph launch sync failed");
                }
                hidden_dev = self
                    .cached_prefill_graph
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .hidden_out
                    .clone();
                skip_layer_loop = true;
            } else {
                drop(graph_cache);
                // CAPTURE on the 2nd call with the same key (the 1st ran
                // eagerly and allocated all scratch buffers).
                let should_capture = {
                    let last = self.prefill_last_key.borrow();
                    last.as_ref().is_some_and(|k| k == &key)
                };
                *self.prefill_last_key.borrow_mut() = Some(key);
                if should_capture {
                    // Pre-allocate the residual-add pad buffers for this
                    // seq_len before capture (the eager first call already
                    // created them; this is belt-and-suspenders for the
                    // h != h_pad models whose pad path allocates).
                    self.ensure_residual_pad_bufs(seq_len);
                    // Drain v0.5.0's deferred frees before capturing (see
                    // quiesce_retirement_before_capture): the eager first
                    // call dropped layer temporaries whose frees would land
                    // on this capturing stream.
                    self.quiesce_retirement_before_capture(&stream);
                    let relaxed =
                        cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
                    unsafe {
                        stream
                            .begin_capture(relaxed)
                            .expect("prefill graph begin_capture failed");
                    }
                    prefill_capturing = true;
                }
            }
        } else {
            *self.prefill_last_key.borrow_mut() = None;
        }

        if !skip_layer_loop {
            for layer in 0..cfg.num_layers {
                let (
                    ref input_ln_name,
                    ref post_ln_name,
                    ref q_w_name,
                    ref k_w_name,
                    ref v_w_name,
                    ref o_w_name,
                    ref gate_w_name,
                    ref up_w_name,
                    ref down_w_name,
                ) = layer_names[layer];

                // EAGLE taps (prefill): the chunk's rows entering this layer.
                self.eagle_tap_layer(0, layer, &hidden_dev, seq_len, self.h_pad, true);
                self.eagle_tap_layer(1, layer, &hidden_dev, seq_len, self.h_pad, true);
                self.eagle_tap_layer(2, layer, &hidden_dev, seq_len, self.h_pad, true);

                // -- 2a. Pre-attention RMSNorm (GPU) -------------------------------
                // hidden_dev is already on device -- no upload needed.
                // For decode (seq_len=1) use scratch buffers to avoid 3 api::zeros.sync_on
                // per call (168 blocking allocs per token across 28 layers).
                let input_ln_w_dev = self
                    .norm_weights
                    .get(input_ln_name)
                    .expect("CutileGpuModel: input_layernorm weight not pre-uploaded");
                let normed_dev = if seq_len == 1 {
                    self.cutile_rmsnorm
                        .forward_device_fused_scratch(
                            self.matmul.stream(),
                            hidden_dev.clone(),
                            input_ln_w_dev,
                            seq_len,
                            h,
                            self.h_pad,
                            cfg.layer_norm_eps,
                            &mut self.pre_attn_norm_scratch.borrow_mut(),
                        )
                        .expect("CutileGpuModel: pre-attention RMSNorm failed")
                } else {
                    self.cutile_rmsnorm
                        .forward_device_fused_scratch(
                            self.matmul.stream(),
                            hidden_dev.clone(),
                            input_ln_w_dev,
                            seq_len,
                            h,
                            self.h_pad,
                            cfg.layer_norm_eps,
                            &mut self.prefill_pre_attn_norm_scratch.borrow_mut(),
                        )
                        .expect("CutileGpuModel: pre-attention RMSNorm failed")
                };

                // -- 2b. QKV projections -- device-to-device -----------------------
                // For Q2_0 models: gemm_any_d2d_slot dequantizes on-GPU (m=1 only).
                // For f32 models: same path as before, synchronous.
                // For prefill (m>1): Q2_0 falls back to dequantized f32 GEMM.
                // Shared-quantize group: q/k/v project the same normed
                // activation -- the mmq wrappers quantize it ONCE (cache
                // keyed by the activation pointer, cleared at the group
                // boundary below; byte-identical outputs).
                self.quant_share_active.set(true);
                let q_dev = self.gemm_any_d2d_slot(&normed_dev, q_w_name, seq_len, SLOT_Q);
                let k_dev = self.gemm_any_d2d_slot(&normed_dev, k_w_name, seq_len, SLOT_K);
                let v_dev = self.gemm_any_d2d_slot(&normed_dev, v_w_name, seq_len, SLOT_V);
                self.quant_share_active.set(false);
                self.quant_share_gen.set(self.quant_share_gen.get() + 1);
                // QKV biases (Qwen2/Phi) -- this prefill path bypasses
                // dispatch_qkv_multistream, so apply here (before rope).
                let bias_of =
                    |w: &str| format!("{}.bias", w.strip_suffix(".weight").unwrap_or(w));
                let q_dev = self.apply_qkv_bias(q_dev, &bias_of(q_w_name), SLOT_Q);
                let k_dev = self.apply_qkv_bias(k_dev, &bias_of(k_w_name), SLOT_K);
                let v_dev = self.apply_qkv_bias(v_dev, &bias_of(v_w_name), SLOT_V);

                // -- 2c. RoPE (GPU) -- rotate Q and K entirely on device -----------
                // Prefill uses the dedicated scratch pair: buffers grow to the
                // chunk size once (ensure_capacity) and cos/sin upload once per
                // chunk (cached across layers) -- layers 2..N run 3 async kernels
                // with zero host work and zero H2D.  Previously every layer
                // recomputed cos/sin on the CPU (num_sh*half transcendentals x2),
                // did 2 blocking H2D uploads, 5 blocking allocs and a full stream
                // synchronize via the forward_device fallback.
                let (q_rot_dev, k_rot_dev) = if !cfg.use_alibi {
                    let shared_stream = self.matmul.stream();
                    let qr = self
                        .cutile_rope
                        .forward_device_scratch(
                            &Self::g4_flat(&q_dev),
                            &positions,
                            seq_len,
                            n_heads,
                            head_dim,
                            cfg.rope_theta,
                            &mut self.prefill_q_rope_scratch.borrow_mut(),
                            shared_stream,
                        )
                        .expect("CutileGpuModel: GPU RoPE for Q failed");
                    let kr = self
                        .cutile_rope
                        .forward_device_scratch(
                            &Self::g4_flat(&k_dev),
                            &positions,
                            seq_len,
                            n_kv_heads,
                            head_dim,
                            cfg.rope_theta,
                            &mut self.prefill_k_rope_scratch.borrow_mut(),
                            shared_stream,
                        )
                        .expect("CutileGpuModel: GPU RoPE for K failed");
                    (qr, kr)
                } else {
                    // ALiBi: no rotation -- keep Q/K tensors on device as-is.
                    (q_dev.clone(), k_dev.clone())
                };
                if self.debug_nan_trace {
                    self.nan_report(&format!("L{layer} pre-attn-norm"), &normed_dev);
                    self.nan_report(&format!("L{layer} q-proj"), &q_dev);
                    self.nan_report(&format!("L{layer} k-proj"), &k_dev);
                    self.nan_report(&format!("L{layer} v-proj"), &v_dev);
                    self.nan_report(&format!("L{layer} q-rot"), &q_rot_dev);
                    self.nan_report(&format!("L{layer} k-rot"), &k_rot_dev);
                }

                // -- 2d. KV-cache append -------------------------------------------
                // When device attention will consume the cache this call (decode,
                // or prefill via `prefill_attention_device`), use the GPU-only
                // append path that omits the D->H host-mirror update.  This
                // eliminates 2 x n_layers blocking D->H `sync_on` calls per token
                // (56 for a 28-layer model) which were serialising the GPU
                // pipeline -- and, for prefill, 2 per layer per chunk.
                //
                // If we exceed the GPU KV cache capacity or need host attention
                // (capacity overflow or TEMPURA_NO_GPU_ATTN=1), fall back to the
                // full `append_device` which also updates the host mirror; the
                // mirror was already synced above in that case.
                let use_gpu_attention = if seq_len == 1 {
                    gpu_kv_cache.has_device_kv()
                } else {
                    prefill_device_attn
                };
                if use_gpu_attention {
                    gpu_kv_cache
                        .append_device_gpu_only(layer, &k_rot_dev, &v_dev, seq_len)
                        .expect("CutileGpuModel: GPU KV cache append (gpu-only) failed");
                } else {
                    gpu_kv_cache
                        .append_device(layer, &k_rot_dev, &v_dev, seq_len)
                        .expect("CutileGpuModel: GPU KV cache append failed");
                }

                // kv_len includes the tokens just appended.
                let kv_len = gpu_kv_cache.seq_len() + seq_len;

                // -- 2e. Attention -------------------------------------------------
                let scale = 1.0 / (head_dim as f32).sqrt();

                // For decode (seq_len=1) with the GPU KV cache active: run the fused
                // `cutile_decode_attn` kernel which reads Q, K, V entirely on device,
                // eliminating all PCIe traffic for the KV cache.  At context length L
                // this saves 2 x L x n_kv_heads x head_dim x 4 bytes per layer per
                // token -- dominant PCIe traffic at long context.
                //
                // Falls back to the host-based path when:
                //   - seq_len > 1 (prefill): GPU flash attention via forward_batched
                //   - seq_len == 1 but kv_len > GPU_KV_MAX_SEQ_LEN: CPU GQA fallback
                let attn_padded_dev = if seq_len == 1 && gpu_kv_cache.has_device_kv()
                    && gpu_kv_cache.kv_f32()
                {
                    // GPU decode attention: Q on device, K/V from GPU-resident cache.
                    // Use scratch variant to eliminate the per-call api::zeros.sync_on
                    // allocation (a full stream sync + cudaMallocAsync) -- saves 28
                    // blocking allocs per decode token across all layers.
                    let (k_dev_full, v_dev_full) = gpu_kv_cache.kv_device_tensors(layer).expect("wrapper session cache is f32");
                    let attn_out_dev = self
                        .flash_attn
                        .decode_attention_device_scratch(
                            &q_rot_dev,
                            &k_dev_full,
                            &v_dev_full,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            scale,
                            self.matmul.stream(),
                            &mut self.attn_out_scratch.borrow_mut(),
                        )
                        .expect("CutileGpuModel: GPU decode attention failed");
                    // Pad [q_dim] -> [1, q_pad] for O projection via GPU D->D copy.
                    self.attn_out_to_oproj_device(&attn_out_dev, q_dim, self.q_pad)
                } else if prefill_device_attn {
                    // Prefill: fully on-device attention over the GPU KV cache.
                    // PAGED (p20): the K/V tiles are gathered straight from
                    // the interleaved pool through the block table (kv_len
                    // read on device) -- the 2x cutile_gather_heads + the
                    // head-major K/V scratch are skipped.  TEMPURA_NO_PAGED_
                    // ATTN=1 bisects back to the gather/scatter chain.
                    // f16/e4m3 pools ALWAYS take the paged path (the gather
                    // chain's cutile_gather_heads is f32-only).
                    let use_paged = std::env::var("TEMPURA_NO_PAGED_ATTN").as_deref() != Ok("1")
                        || !gpu_kv_cache.kv_f32();
                    let attn_flat = if use_paged {
                        let (views, block_table, kv_len_dev) = gpu_kv_cache
                            .paged_attn_inputs(layer, head_dim, kv_len)
                            .expect("CutileGpuModel: paged_attn_inputs failed");
                        let attn_flat = match views {
                            crate::cutile_kv_cache::PagedAttnViews::F32(k_pool, v_pool) => {
                                // Tensor-core FA (f16 operands, f32 acc --
                                // llama.cpp's flash_attn_ext_f16 class) on
                                // the f32 pool; the numerics class differs
                                // from the scalar f32 kernel, gated by the
                                // MMLU/ppl battery.  TEMPURA_NO_TC_ATTN=1
                                // bisects back to the f32 kernel.
                                let use_tc =
                                    std::env::var("TEMPURA_NO_TC_ATTN").as_deref() != Ok("1");
                                if use_tc {
                                    self.flash_attn
                                        .prefill_attention_device_paged_tc(
                                            &q_rot_dev,
                                            &k_pool,
                                            &v_pool,
                                            &block_table,
                                            &kv_len_dev,
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv_heads,
                                            head_dim,
                                            scale,
                                            self.matmul.stream(),
                                            &mut self.prefill_attn_scratch.borrow_mut(),
                                            None,
                                        )
                                        .expect("CutileGpuModel: GPU TC paged prefill attention failed")
                                } else {
                                    self.flash_attn
                                        .prefill_attention_device_paged(
                                            &q_rot_dev,
                                            &k_pool,
                                            &v_pool,
                                            &block_table,
                                            &kv_len_dev,
                                            seq_len,
                                            kv_len,
                                            n_heads,
                                            n_kv_heads,
                                            head_dim,
                                            scale,
                                            self.matmul.stream(),
                                            &mut self.prefill_attn_scratch.borrow_mut(),
                                            None,
                                        )
                                        .expect("CutileGpuModel: GPU paged prefill attention failed")
                                }
                            }
                            crate::cutile_kv_cache::PagedAttnViews::F16(k_pool, v_pool) => self
                                .flash_attn
                                .prefill_attention_device_paged_f16(
                                    &q_rot_dev,
                                    &k_pool,
                                    &v_pool,
                                    &block_table,
                                    &kv_len_dev,
                                    seq_len,
                                    kv_len,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    scale,
                                    self.matmul.stream(),
                                    &mut self.prefill_attn_scratch.borrow_mut(),
                                )
                                .expect("CutileGpuModel: GPU f16 paged prefill attention failed"),
                            crate::cutile_kv_cache::PagedAttnViews::E4M3(k_pool, v_pool) => self
                                .flash_attn
                                .prefill_attention_device_paged_e4m3(
                                    &q_rot_dev,
                                    &k_pool,
                                    &v_pool,
                                    &block_table,
                                    &kv_len_dev,
                                    seq_len,
                                    kv_len,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    scale,
                                    self.matmul.stream(),
                                    &mut self.prefill_attn_scratch.borrow_mut(),
                                )
                                .expect("CutileGpuModel: GPU e4m3 paged prefill attention failed"),
                        };
                        attn_flat
                    } else {
                        // gather Q/K/V -> one multi-head flash-attn launch ->
                        // scatter, all async on the stream; the O-proj input is
                        // padded via D->D copy below.  Zero PCIe, zero host syncs.
                        let (k_dev_full, v_dev_full) = gpu_kv_cache.kv_device_tensors(layer).expect("wrapper session cache is f32");
                        self.flash_attn
                            .prefill_attention_device(
                                &q_rot_dev,
                                &k_dev_full,
                                &v_dev_full,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                scale,
                                self.matmul.stream(),
                                &mut self.prefill_attn_scratch.borrow_mut(),
                            )
                            .expect("CutileGpuModel: GPU prefill attention failed")
                    };
                    self.attn_out_to_oproj_device_m(&attn_flat, q_dim, self.q_pad, seq_len)
                } else {
                    // Host-based path: prefill (GPU flash attn) or long-context fallback.
                    let q_rot_host = self.download_device_tensor(&q_rot_dev);
                    let (k_slice, v_slice) = gpu_kv_cache.get_kv_host_slices(layer, kv_len);
                    let mut attn_output = vec![0.0f32; seq_len * n_heads * head_dim];

                    if seq_len == 1 {
                        // CPU GQA fallback for kv_len > GPU_KV_MAX_SEQ_LEN.
                        let heads_per_group = n_heads / n_kv_heads;
                        let mut scores = vec![0.0f32; kv_len];
                        for h in 0..n_heads {
                            let kv_h = h / heads_per_group;
                            let q_head = &q_rot_host[h * head_dim..(h + 1) * head_dim];
                            let kv_k = &k_slice[kv_h * head_dim..];
                            let kv_v = &v_slice[kv_h * head_dim..];

                            for t in 0..kv_len {
                                let k_tok = &kv_k[t * n_kv_heads * head_dim
                                    ..t * n_kv_heads * head_dim + head_dim];
                                scores[t] =
                                    q_head.iter().zip(k_tok).map(|(a, b)| a * b).sum::<f32>()
                                        * scale;
                            }

                            let max_s = scores[..kv_len]
                                .iter()
                                .cloned()
                                .fold(f32::NEG_INFINITY, f32::max);
                            let sum: f32 = scores[..kv_len]
                                .iter_mut()
                                .map(|s| {
                                    *s = (*s - max_s).exp();
                                    *s
                                })
                                .sum();
                            for s in &mut scores[..kv_len] {
                                *s /= sum;
                            }

                            let out_head = &mut attn_output[h * head_dim..(h + 1) * head_dim];
                            for v_d in 0..head_dim {
                                out_head[v_d] = 0.0;
                            }
                            for t in 0..kv_len {
                                let v_tok = &kv_v[t * n_kv_heads * head_dim
                                    ..t * n_kv_heads * head_dim + head_dim];
                                for d in 0..head_dim {
                                    out_head[d] += scores[t] * v_tok[d];
                                }
                            }
                        }
                    } else {
                        // Prefill: GPU flash attention (amortises CUDA overhead over many rows).
                        self.flash_attn
                            .forward_batched(
                                &q_rot_host,
                                k_slice,
                                v_slice,
                                &mut attn_output,
                                1,
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                scale,
                            )
                            .expect("CutileGpuModel: flash attention failed");
                    }

                    self.to_device_padded(&attn_output, seq_len, q_dim, self.q_pad)
                };

                // -- 2f. O projection -- device-to-device --------------------------
                let o_dev = self.gemm_any_d2d_slot(&attn_padded_dev, o_w_name, seq_len, SLOT_O);
                if self.debug_nan_trace {
                    self.nan_report(&format!("L{layer} attn-out"), &attn_padded_dev);
                    self.nan_report(&format!("L{layer} o-proj"), &o_dev);
                }

                // Gemma-2: norm the attention OUTPUT before the residual add
                // (GGUF post_attention_norm) -- on the h_pad-strided padded
                // tensor (pad first; the rmsnorm consumes h_pad-strided rows).
                let o_padded =
                    self.pad_rows_device(&o_dev, h, self.h_pad, seq_len, &self.oproj_pad_scratch);
                let o_padded = match self
                    .norm_weights
                    .get(&o_w_name.replace("o_proj.weight", "post_attention_norm.weight"))
                {
                    Some(w) => self
                        .cutile_rmsnorm
                        .forward_device_fused_scratch(
                            self.matmul.stream(),
                            o_padded,
                            w,
                            seq_len,
                            h,
                            self.h_pad,
                            cfg.layer_norm_eps,
                            &mut self.prefill_attn_post_norm_scratch.borrow_mut(),
                        )
                        .expect("Gemma attn post-norm (prefill) failed"),
                    None => o_padded,
                };
                let o_padded: Arc<Tensor<f32>> = if o_padded.size() == seq_len * self.h_pad {
                    o_padded
                        .clone()
                        .reshape(&[seq_len * self.h_pad])
                        .expect("Gemma attn post-norm reshape (prefill)")
                        .into()
                } else {
                    // Oversized shared Q6K kpar scratch: the add reads only
                    // the first seq_len*h_pad elements via its explicit count.
                    o_padded.clone()
                };

                // -- 2g. Residual add (GPU) ----------------------------------------
                // o_padded is already h_pad-strided (pad + Gemma post-norm
                // above; for non-Gemma models it is the plain pad).
                hidden_dev = if seq_len == 1 {
                    self.add_device_scratch(
                        &hidden_dev,
                        &o_padded,
                        seq_len * self.h_pad,
                        &mut self.post_attn_add_scratch.borrow_mut(),
                    )
                } else {
                    self.add_device_scratch(
                        &hidden_dev,
                        &o_padded,
                        seq_len * self.h_pad,
                        &mut self.prefill_post_attn_add_scratch.borrow_mut(),
                    )
                };

                // -- 2h. Post-attention RMSNorm (GPU) -----------------------------
                // hidden_dev is already updated on device -- no upload needed.
                let post_ln_w_dev = self
                    .norm_weights
                    .get(post_ln_name)
                    .expect("CutileGpuModel: post_attention_layernorm weight not pre-uploaded");
                let normed2_dev = if seq_len == 1 {
                    self.cutile_rmsnorm
                        .forward_device_fused_scratch(
                            self.matmul.stream(),
                            hidden_dev.clone(),
                            post_ln_w_dev,
                            seq_len,
                            h,
                            self.h_pad,
                            cfg.layer_norm_eps,
                            &mut self.post_attn_norm_scratch.borrow_mut(),
                        )
                        .expect("CutileGpuModel: post-attention RMSNorm failed")
                } else {
                    self.cutile_rmsnorm
                        .forward_device_fused_scratch(
                            self.matmul.stream(),
                            hidden_dev.clone(),
                            post_ln_w_dev,
                            seq_len,
                            h,
                            self.h_pad,
                            cfg.layer_norm_eps,
                            &mut self.prefill_post_attn_norm_scratch.borrow_mut(),
                        )
                        .expect("CutileGpuModel: post-attention RMSNorm failed")
                };

                // -- 2i. FFN gate + up -- device-to-device -------------------------
                // For Q2_0 models gemm_any_d2d_slot dispatches on-GPU dequant (synchronous).
                // For f32 models the synchronous gemm_d2d_slot path is used.
                // Prefill (m>1): the UP projection first tries the fused
                // gemm+SiLU-epilogue variant (reads the gate projection's output
                // in the store epilogue -- eliminates the separate silu_mul
                // kernel's re-read of the up matrix); falls back wholesale.
                // Shared-quantize group: gate/up project the same normed2
                // activation (same cache discipline as the QKV group above).
                // The flag stays ON through the up GEMM (nested in the
                // silu-epilogue match below); nothing between the two GEMMs
                // consults the cache. Cleared after the binding, before
                // down_proj (whose silu output is a fresh activation).
                self.quant_share_active.set(true);
                // GLU-fused mmq first (2026-11-30): gate+up+silu in ONE
                // launch when both weights are Q4K and the fused kernel is
                // loaded -- bit-identical to the unfused pair (probe-gated);
                // TEMPURA_NO_GLU_MMQ=1 bisects back to the sequence below.
                // On the fused path `gate_dev` holds the SILU OUTPUT (the
                // only post-gate tensor that exists) -- the nan-trace and
                // DN_DUMP labels are approximate there.
                let want_glu =
                    seq_len > 1 && cfg.hidden_act != crate::config::HiddenAct::GeGLU;
                let glu_fused = if want_glu {
                    self.gemm_q4k_prefill_glu_batch(
                        &normed2_dev, gate_w_name, up_w_name, seq_len,
                    )
                } else {
                    None
                };
                let gate_dev = match &glu_fused {
                    Some(act) => act.clone(),
                    None => self.gemm_any_d2d_slot(&normed2_dev, gate_w_name, seq_len, SLOT_GATE),
                };
                let (gate_silu_n_dev, up_dev_dbg) = if let Some(act) = glu_fused {
                    (act, None)
                } else if seq_len > 1
                    && cfg.hidden_act != crate::config::HiddenAct::GeGLU
                {
                    match self.gemm_mxfp4_prefill_ep(
                        &normed2_dev,
                        up_w_name,
                        seq_len,
                        SLOT_UP,
                        PrefillEpilogue::Silu(&gate_dev),
                    ) {
                        Some(act) => (act, None),
                        None => {
                            let up_dev =
                                self.gemm_any_d2d_slot(&normed2_dev, up_w_name, seq_len, SLOT_UP);
                            let act = self
                                .cutile_elementwise
                                .silu_mul_device_scratch(
                                    &gate_dev,
                                    &up_dev,
                                    seq_len,
                                    inter,
                                    &mut self.prefill_silu_scratch.borrow_mut(),
                                    &self.matmul.stream(),
                                )
                                .expect("CutileGpuModel: GPU SiLU-mul failed");
                            (act, Some(up_dev))
                        }
                    }
                } else {
                    let up_dev = self.gemm_any_d2d_slot(&normed2_dev, up_w_name, seq_len, SLOT_UP);
                    // Gemma GeGLU: GELU gating. m>1 uses the PREFILL scratch
                    // -- routing it through the decode scratch (silu_out_)
                    // resized that buffer and forced a realloc inside the
                    // decode CUDA graph capture (DriverError 900).
                    let is_geglu = cfg.hidden_act == crate::config::HiddenAct::GeGLU;
                    let act = if is_geglu {
                        let scratch = if seq_len > 1 {
                            &mut self.prefill_silu_scratch.borrow_mut()
                        } else {
                            &mut self.silu_out_scratch.borrow_mut()
                        };
                        self.cutile_elementwise
                            .gelu_mul_device_scratch(
                                &gate_dev,
                                &up_dev,
                                seq_len,
                                inter,
                                scratch,
                                &self.matmul.stream(),
                            )
                            .expect("CutileGpuModel: GPU GELU-mul failed")
                    } else {
                        self.cutile_elementwise
                            .silu_mul_device_scratch(
                                &gate_dev,
                                &up_dev,
                                seq_len,
                                inter,
                                &mut self.silu_out_scratch.borrow_mut(),
                                &self.matmul.stream(),
                            )
                            .expect("CutileGpuModel: GPU SiLU-mul failed")
                    };
                    (act, Some(up_dev))
                };
                self.quant_share_active.set(false);
                self.quant_share_gen.set(self.quant_share_gen.get() + 1);
                if self.debug_nan_trace {
                    self.nan_report(&format!("L{layer} post-attn-hidden"), &hidden_dev);
                    self.nan_report(&format!("L{layer} post-attn-norm"), &normed2_dev);
                    self.nan_report(&format!("L{layer} gate-dev"), &gate_dev);
                    if let Some(up_dev) = &up_dev_dbg {
                        self.nan_report(&format!("L{layer} up-dev"), up_dev);
                    }
                }

                // -- 2k. FFN down -- device-to-device ------------------------------
                // Pad gate_silu from inter to inter_pad for the down_proj GEMM.
                // When inter == inter_pad (pow-2 models) this is a free reshape.
                // For seq_len==1 with non-power-of-2 inter (e.g. Llama-3.1-8B inter=14336):
                // use GPU D->D copy into the pre-zeroed inter_pad scratch to avoid 32 D->H
                // stream syncs per token -- the dominant bottleneck before this fix.
                // For seq_len>1: pass the COMPACT [seq_len, inter] silu output -- the
                // q6k sm120 batch fast path in gemm_any_d2d_slot consumes it directly
                // (same layout the batch-decode path feeds the same kernel). The
                // host-dequant f32 fallback pads to inter_pad internally; the old
                // D->H->D pad here cost a full download+upload round-trip per layer.
                let gate_silu_dev = if self.inter_pad == inter {
                    gate_silu_n_dev
                } else if seq_len == 1 {
                    let stream = self.matmul.stream();
                    let pad_arc = self
                        .down_proj_pad_scratch
                        .borrow_mut()
                        .take()
                        .and_then(|arc| Arc::try_unwrap(arc).ok())
                        .unwrap_or_else(|| {
                            api::zeros::<f32>(&[self.inter_pad])
                                .sync_on(stream)
                                .expect("down_proj_pad: fallback alloc failed")
                        });
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            pad_arc.device_pointer().cu_deviceptr(),
                            gate_silu_n_dev.device_pointer().cu_deviceptr(),
                            inter,
                            stream,
                        )
                        .expect("down_proj_pad D->D copy failed");
                    }
                    let result = Arc::new(pad_arc);
                    *self.down_proj_pad_scratch.borrow_mut() = Some(result.clone());
                    result
                } else {
                    gate_silu_n_dev
                };
                let down_fused = if seq_len > 1 && self.h_pad == h {
                    self.gemm_mxfp4_prefill_ep(
                        &gate_silu_dev,
                        down_w_name,
                        seq_len,
                        SLOT_DOWN,
                        PrefillEpilogue::AddRes(&hidden_dev),
                    )
                } else {
                    None
                };
                hidden_dev = match down_fused {
                    // The new hidden is produced directly in the SLOT_DOWN buffer
                    // (residual added in the store epilogue). In-place safe: each
                    // epilogue thread reads res[row, col] before writing
                    // c[row, col] at the same address -- relevant because hidden
                    // may BE the previous layer's SLOT_DOWN buffer.
                    Some(new_hidden) => new_hidden,
                    None => {
                        let down_dev =
                            self.gemm_any_d2d_slot(&gate_silu_dev, down_w_name, seq_len, SLOT_DOWN);
                        if self.debug_nan_trace {
                            self.nan_report(&format!("L{layer} gate-silu"), &gate_silu_dev);
                            self.nan_report(&format!("L{layer} down-proj"), &down_dev);
                        }

                        // Gemma-2: norm the FFN OUTPUT before the residual add
                        // (GGUF post_ffw_norm) -- on the h_pad-strided padded
                        // tensor (pad first; the rmsnorm consumes h_pad rows).
                        let down_padded = self.pad_rows_device(
                            &down_dev,
                            h,
                            self.h_pad,
                            seq_len,
                            &self.down_pad_scratch,
                        );
                        let down_padded = match self.norm_weights.get(
                            &down_w_name.replace("down_proj.weight", "post_ffw_norm.weight"),
                        ) {
                            Some(w) => self
                                .cutile_rmsnorm
                                .forward_device_fused_scratch(
                                    self.matmul.stream(),
                                    down_padded,
                                    w,
                                    seq_len,
                                    h,
                                    self.h_pad,
                                    cfg.layer_norm_eps,
                                    &mut self.prefill_ffn_post_norm_scratch.borrow_mut(),
                                )
                                .expect("Gemma ffn post-norm (prefill) failed"),
                            None => down_padded,
                        };
                        let down_padded: Arc<Tensor<f32>> =
                            if down_padded.size() == seq_len * self.h_pad {
                                down_padded
                                    .clone()
                                    .reshape(&[seq_len * self.h_pad])
                                    .expect("Gemma ffn post-norm reshape (prefill)")
                                    .into()
                            } else {
                                // Oversized shared Q6K kpar scratch: the add
                                // reads only the first seq_len*h_pad elements
                                // via its explicit count.
                                down_padded.clone()
                            };
                        if seq_len == 1 {
                            self.add_device_scratch(
                                &hidden_dev,
                                &down_padded,
                                seq_len * self.h_pad,
                                &mut self.ffn_add_scratch.borrow_mut(),
                            )
                        } else {
                            self.add_device_scratch(
                                &hidden_dev,
                                &down_padded,
                                seq_len * self.h_pad,
                                &mut self.prefill_ffn_add_scratch.borrow_mut(),
                            )
                        }
                    }
                };
                if self.debug_nan_trace {
                    self.nan_report(&format!("L{layer} post-ffn-hidden"), &hidden_dev);
                }
            }
        } // !skip_layer_loop

        // -- Prefill graph capture end + launch ---------------------------------
        if prefill_capturing {
            let stream = self.matmul.stream();
            let cu_stream = stream.cu_stream();
            let cu_graph = unsafe {
                stream
                    .end_capture()
                    .expect("prefill graph end_capture failed")
            };
            let mut cu_exec_uninit = MaybeUninit::<cuda_core::sys::CUgraphExec>::uninit();
            unsafe {
                cuda_core::sys::cuGraphInstantiateWithFlags(
                    cu_exec_uninit.as_mut_ptr(),
                    cu_graph,
                    0,
                );
            }
            let cu_exec = unsafe { cu_exec_uninit.assume_init() };
            // Pre-stage on the device (same recipe as the decode graph).
            let rc_up = unsafe { cuda_core::sys::cuGraphUpload(cu_exec, cu_stream) };
            if rc_up != 0 {
                eprintln!("[prefill_graph] cuGraphUpload rc={rc_up} (continuing)");
            }
            // Store the graph + the final hidden-state pointer.
            let captured_k_ptrs: Vec<u64> = (0..cfg.num_layers)
                .map(|l| {
                    gpu_kv_cache
                        .kv_device_tensors(l)
                            .expect("wrapper session cache is f32")
                        .0
                        .device_pointer()
                        .cu_deviceptr()
                })
                .collect();
            let captured_v_ptrs: Vec<u64> = (0..cfg.num_layers)
                .map(|l| {
                    gpu_kv_cache
                        .kv_device_tensors(l)
                            .expect("wrapper session cache is f32")
                        .1
                        .device_pointer()
                        .cu_deviceptr()
                })
                .collect();
            *self.cached_prefill_graph.borrow_mut() = Some(PrefillGraph {
                cu_exec,
                cu_graph,
                device: Arc::new(stream.context().device()),
                seq_len,
                positions: positions.clone(),
                captured_k_ptrs,
                captured_v_ptrs,
                hidden_out: hidden_dev.clone(),
            });
            // Launch the graph (capture recorded but did not execute).
            unsafe {
                cuda_core::sys::cuGraphLaunch(cu_exec, cu_stream);
            }
            unsafe {
                stream
                    .synchronize()
                    .expect("prefill graph first launch sync failed");
            }
            eprintln!(
                "[prefill_graph] captured {seq_len}-token chunk ({} nodes approx)",
                cfg.num_layers * 25
            );
        }

        // -- 3. Final norm + lm_head --------------------------------------------
        // For decode (seq_len=1) hidden_dev IS the last token -- pass it directly
        // to the final RMSNorm, skipping the unnecessary D->H download + H->D re-upload
        // that the prefill path needs to extract just the last token row.
        let final_norm_w_dev = self
            .norm_weights
            .get("model.norm.weight")
            .expect("CutileGpuModel: model.norm.weight not pre-uploaded");
        let last_dev = if seq_len == 1 {
            self.cutile_rmsnorm
                .forward_device_fused(
                    self.matmul.stream(),
                    hidden_dev,
                    final_norm_w_dev,
                    1,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                )
                .expect("CutileGpuModel: final RMSNorm failed")
        } else {
            // Prefill: D->D copy of just the last token's hidden row.  The
            // old path downloaded the whole [seq, h_pad] hidden state
            // (blocking full-stream sync + PCIe round trip) to extract one
            // row on the CPU and re-upload it.  The buffer is pre-allocated
            // (stable address, reused across calls -- the old per-call
            // api::zeros.sync_on is illegal during CUDA graph capture).
            let stream = self.matmul.stream();
            let last_flat: Arc<Tensor<f32>> = {
                let mut lr = self.prefill_last_row.borrow_mut();
                match lr.take() {
                    Some(arc) => match Arc::try_unwrap(arc) {
                        Ok(tensor) => Arc::new(
                            tensor
                                .reshape(&[self.h_pad])
                                .expect("last-row reshape failed"),
                        ),
                        Err(arc_back) => {
                            *lr = Some(arc_back);
                            Arc::new(
                                api::zeros::<f32>(&[self.h_pad])
                                    .sync_on(stream)
                                    .expect("last-row fallback alloc failed"),
                            )
                        }
                    },
                    None => Arc::new(
                        api::zeros::<f32>(&[self.h_pad])
                            .sync_on(stream)
                            .expect("last-row first alloc failed"),
                    ),
                }
            };
            // Store a clone back for the next call (the rmsnorm consumes
            // the original Arc; the clone keeps the device memory alive).
            *self.prefill_last_row.borrow_mut() = Some(last_flat.clone());
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    last_flat.device_pointer().cu_deviceptr(),
                    hidden_dev.device_pointer().cu_deviceptr()
                        + (((seq_len - 1) * self.h_pad) as u64 * 4),
                    self.h_pad,
                    stream,
                )
                .expect("CutileGpuModel: last-row D->D copy failed");
            }
            self.cutile_rmsnorm
                .forward_device_fused(
                    stream,
                    last_flat,
                    final_norm_w_dev,
                    1,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                )
                .expect("CutileGpuModel: final RMSNorm failed")
        };

        // Prefill lm_head over the LAST row only. MEASURED WASH
        // (2026-11-28): the q6k mmq kernel at m=1 (n=128256 -> 1002 CTAs)
        // matches the kpar GEMV's ~0.43 ms end-to-end -- the per-CTA
        // cp.async staging + barrier chain does not amortize over a single
        // token. OPT-IN via TEMPURA_LM_HEAD_MMQ=1 (kept for follow-up J/tile
        // work at small m); default stays the decode-class kpar GEMV so the
        // prefill logits keep byte-identity with the decode path's class.
        let logits_dev = if seq_len > 1
            && prefill_precision_exact()
            && std::env::var("TEMPURA_LM_HEAD_MMQ").as_deref() == Ok("1")
        {
            match self.lm_head_mmq_last_row(&last_dev) {
                Some(l) => l,
                None => self.lm_head_gemm(&last_dev, 1, SLOT_LOGITS),
            }
        } else {
            self.lm_head_gemm(&last_dev, 1, SLOT_LOGITS)
        };
        self.download_logits(&logits_dev)
    }

    /// Prefill-only lm_head over one row through the q6k mmq kernel.
    /// Returns None when the shape/kernel availability does not fit (the
    /// caller falls back to the kpar GEMV).
    fn lm_head_mmq_last_row(&self, a: &Arc<Tensor<f32>>) -> Option<Arc<Tensor<f32>>> {
        let oxide6 = self.oxide_q6k_gemv.as_ref()?;
        if !oxide6.has_mmq_batch() {
            return None;
        }
        let oxide4 = self.oxide_q4k_gemv.as_ref()?;
        let dw = self.device_weights_q6k.get("lm_head.weight")?;
        let k = dw.k_blocks * 256;
        let n = dw.n;
        // Exact [k] activation only: h == h_pad == k (the mmq x-slice
        // reads x[0..k]; a padded tail would silently quantize padding).
        if n % 128 != 0 || a.size() != k {
            return None;
        }
        let stream = self.matmul.stream();
        let out = {
            let mut pool = self.prefill_scratch.borrow_mut();
            if pool[SLOT_LOGITS].as_ref().is_none_or(|t| t.size() < n) {
                pool[SLOT_LOGITS] = Some(Arc::new(
                    api::zeros::<f32>(&[n])
                        .sync_on(stream)
                        .expect("lm_head mmq: logits buffer alloc"),
                ));
            }
            pool[SLOT_LOGITS].as_ref().unwrap().clone()
        };
        // Q8_1 scratch for one row (shared pool, keyed (k, 1)).
        let (x_qs, x_ds) = {
            let mut pool = self.nograph.borrow_mut();
            let qs = pool
                .q4k_batch_qs
                .entry((k, 1))
                .or_insert_with(|| {
                    Arc::new(
                        api::zeros::<u32>(&[k / 4])
                            .sync_on(stream)
                            .expect("lm_head mmq: qs alloc"),
                    )
                })
                .clone();
            let ds = pool
                .q4k_batch_ds
                .entry((k, 1))
                .or_insert_with(|| {
                    Arc::new(
                        api::zeros::<u32>(&[k.div_ceil(32)])
                            .sync_on(stream)
                            .expect("lm_head mmq: ds alloc"),
                    )
                })
                .clone();
            (qs, ds)
        };
        oxide4
            .quantize_q8_1_window(a, 0, &x_qs, &x_ds, 1, k)
            .expect("lm_head mmq: Q8_1 quantize failed");
        oxide6
            .forward_mmq_batch_d2d_rows(a, 0, &dw.tensor, &out, 0, 1, n, dw.k_blocks, &x_qs, &x_ds, 64)
            .expect("lm_head mmq: kernel launch failed");
        Some(out)
    }

    // -- Batch decode CUDA graph ----------------------------------------------

    /// Inner layer-loop for batch decode CUDA graph capture.
    ///
    /// All intermediate tensors are pre-allocated struct fields; no device
    /// allocation or stream synchronisation happens inside this function.
    /// The function body is captured as a CUDA graph on the first call.
    ///
    /// # Assumptions
    /// - All M sequences are **synchronised**: same `kv_write_off` and same
    ///   `position` for every sequence at each decode step.
    /// - All projection weights are Q4K (quantised).
    /// - `q_pad == q_dim` (standard LLaMA/Qwen geometry; no attn-output padding).
    fn forward_batch_decode_inner_graph(
        &self,
        m: usize,
        positions: &[u32], // length m (same value for all in synchronised batch)
        kv_caches: &mut [CutileKvCache],
        use_mxfp4: bool, // if true: MXFP4 tensor-core path for Q/K/O/gate/up
    ) {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = cfg.intermediate_size;
        let inter_pad = self.inter_pad;
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();

        // oxide_q4k batch is required for Q4K projection paths but not for all-MXFP4 models.
        // When use_mxfp4=true and all projections are MXFP4, oxide is never called.
        let oxide = self
            .oxide_q4k_gemv
            .as_ref()
            .filter(|o| o.has_streamk_batch() || o.has_mma_batch() || o.has_sm120_batch());
        if oxide.is_none() && !use_mxfp4 {
            panic!("forward_batch_decode_inner_graph: oxide Q4K sm120 batch required for non-MXFP4 path");
        }

        // Shared write offset (same for all M sequences -- synchronised batch).
        let write_off_ptr = self.d_kv_write_offset.device_pointer().cu_deviceptr();
        let kv_dim_u32 = kv_dim as u32;

        // hidden_dev starts as batch_hidden (pre-loaded with M embeddings before capture).
        // We do NOT borrow_mut here (would conflict); instead we alias via Arc::clone.
        let mut hidden_dev: Arc<Tensor<f32>> = self.batch_hidden.clone();

        // MXFP4 path: sm_120a tensor-core GEMM + on-GPU activation quantization.
        // Gated by use_mxfp4 which is set at graph-capture time and baked into the graph.
        // Two separate graphs: dp4a (use_mxfp4=false) and MXFP4 (use_mxfp4=true).
        let mxfp4_active = use_mxfp4
            && self.mxfp4_gemm.is_some()
            && self.mxfp4_act_packed.is_some()
            && self.mxfp4_act_scales.is_some()
            && !self.device_weights_mxfp4_tiled.is_empty();
        // m_pad: nearest multiple of 16 >= m. For max_batch_graph<=16, always 16.
        let mxfp4_m_pad = 16u32;

        #[allow(clippy::type_complexity)]
        let layer_names: Vec<(
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
        )> = (0..cfg.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                )
            })
            .collect();

        // Refresh the graph-stable RoPE cos/sin rows once per step (gather
        // kernels read the position from d_positions at execution time; inside
        // the CUDA graph they re-gather the right row on every replay). All M
        // sequences share one position (synchronised batch -- graph gate).
        let rope_graph = self.rope_rows_graph_ready(positions[0]);

        for layer in 0..cfg.num_layers {
            let (
                ref input_ln,
                ref post_ln,
                ref qw,
                ref kw,
                ref vw,
                ref ow,
                ref gate_w,
                ref up_w,
                ref down_w,
            ) = layer_names[layer];

            // EAGLE taps (equal-position batch graph body; captured).
            self.eagle_tap_layer(0, layer, &hidden_dev, m, self.h_pad, false);
            self.eagle_tap_layer(1, layer, &hidden_dev, m, self.h_pad, false);
            self.eagle_tap_layer(2, layer, &hidden_dev, m, self.h_pad, false);

            // -- Pre-attention RMSNorm -----------------------------------------
            let input_ln_dev = self.norm_weights.get(input_ln).expect("input_layernorm");
            let normed1 = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    hidden_dev.clone(),
                    input_ln_dev,
                    m,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                    &mut self.batch_pre_attn_norm_scratch.borrow_mut(),
                )
                .expect("batch pre-attn RMSNorm");
            // normed1 is [m, h_pad]; trim to [m * h_pad] for GEMV
            let normed1_flat: Arc<Tensor<f32>> = normed1;

            // -- Q / K / V batch GEMM (MMA tensor-core preferred, dp4a fallback) -
            // gemv_q4k_h is only called when the weight is Q4K; oxide must be Some then.
            let gemv_q4k_h = |a: &Arc<Tensor<f32>>,
                              wname: &str,
                              out: &Arc<Tensor<f32>>,
                              n: usize,
                              k_blocks: usize| {
                let dw = self
                    .device_weights_q4k
                    .get(wname)
                    .unwrap_or_else(|| panic!("batch inner: Q4K weight {wname} missing"));
                let ox =
                    oxide.unwrap_or_else(|| panic!("batch inner: oxide Q4K required for Q4K path"));
                if ox.has_streamk_batch() {
                    ox.forward_streamk_batch_d2d_into(
                        a,
                        &dw.tensor,
                        m,
                        n,
                        k_blocks,
                        &self.batch_q8_qs_h,
                        &self.batch_q8_ds_h,
                        out,
                    )
                    .unwrap_or_else(|e| panic!("batch inner stream-K GEMM {wname}: {e}"));
                } else if ox.has_mma_batch() {
                    ox.forward_mma_batch_d2d_into(
                        a,
                        &dw.tensor,
                        m,
                        n,
                        k_blocks,
                        &self.batch_q8_qs_h,
                        &self.batch_q8_ds_h,
                        out,
                    )
                    .unwrap_or_else(|e| panic!("batch inner MMA GEMM {wname}: {e}"));
                } else {
                    ox.forward_sm120_batch_d2d_into(
                        a,
                        &dw.tensor,
                        m,
                        n,
                        k_blocks,
                        &self.batch_q8_qs_h,
                        &self.batch_q8_ds_h,
                        out,
                    )
                    .unwrap_or_else(|e| panic!("batch inner GEMV {wname}: {e}"));
                }
            };

            // Trim normed1 to compact [m * k] if h_pad != k (k = hidden_size for Q/K/V).
            // dw_q/dw_k are None for all-MXFP4 models (BF16 safetensors); k_h from MXFP4 then.
            let dw_q = self.device_weights_q4k.get(qw.as_str());
            let dw_k = self.device_weights_q4k.get(kw.as_str());

            let k_h = if let Some(dw) = dw_q.as_ref() {
                dw.k_blocks * 256
            } else if let Some(dw_mx) = self.device_weights_mxfp4_tiled.get(qw.as_str()) {
                dw_mx.k
            } else {
                panic!("batch inner: q_proj weight {qw} missing from Q4K and MXFP4");
            };
            let act_h = if self.h_pad == k_h {
                normed1_flat.clone()
            } else {
                let compact = self.batch_normed1.clone();
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            compact.device_pointer().cu_deviceptr() + (r * k_h * 4) as u64,
                            normed1_flat.device_pointer().cu_deviceptr()
                                + (r * self.h_pad * 4) as u64,
                            k_h,
                            stream,
                        )
                        .expect("batch inner: normed compact D->D");
                    }
                }
                compact
            };

            // -- Q / K / V projection dispatch ---------------------------------
            // For Q4_K_M models, Q and K are Q4K (-> MXFP4 available) while
            // V is Q6K (-> no MXFP4, uses per-seq Q6K fallback). Quantize once,
            // then dispatch each projection independently.
            //
            // Hybrid path: if any of Q/K has MXFP4, quantize h-width activation
            // on GPU (no PCIe) and GEMM those projections via tensor cores.
            // V always uses Q4K or Q6K (whichever is available).
            let has_mxfp4_q =
                mxfp4_active && self.device_weights_mxfp4_tiled.contains_key(qw.as_str());
            let has_mxfp4_k =
                mxfp4_active && self.device_weights_mxfp4_tiled.contains_key(kw.as_str());

            // Quantize h-width activation once if any h-width projection uses MXFP4.
            let h_act_quantized = (has_mxfp4_q || has_mxfp4_k) && {
                // Ensure batch_normed1 has valid data for all 16 rows (m_pad=16).
                // When h_pad == k_h, act_h is normed1_flat (m rows only); copy into
                // batch_normed1 so we can quantize with m_pad=16.
                // When h_pad != k_h, act_h IS batch_normed1 (already compacted).
                let act_ptr = act_h.device_pointer().cu_deviceptr();
                let norm1_ptr = self.batch_normed1.device_pointer().cu_deviceptr();
                if act_ptr != norm1_ptr {
                    for r in 0..m {
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                norm1_ptr + (r * k_h * 4) as u64,
                                act_ptr + (r * k_h * 4) as u64,
                                k_h,
                                stream,
                            )
                            .expect("mxfp4: normed1 -> batch_normed1");
                        }
                    }
                }
                let mxfp4 = self.mxfp4_gemm.as_ref().unwrap();
                let packed = self.mxfp4_act_packed.as_ref().unwrap();
                let scales = self.mxfp4_act_scales.as_ref().unwrap();
                let k_h_pad64 = ((k_h + 63) & !63) as u32;
                // m_valid=m: rows m..16 of batch_normed1 are stale and MUST NOT
                // contribute to the shared m16k32 tile-max scale.
                mxfp4
                    .quantize_activation(
                        &self.batch_normed1,
                        packed,
                        scales,
                        mxfp4_m_pad,
                        k_h_pad64,
                        m as u32,
                        cu_stream,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 h-act quant L{layer}: {e}"));
                true
            };

            // V projection: MXFP4 / Q4K batch GEMV / Q6K sequential GEMVs.
            // BF16 (all-MXFP4) models have V in device_weights_mxfp4_tiled.
            // Q4_K_M models have V as Q6K; MXFP4 check first.
            if mxfp4_active && self.device_weights_mxfp4_tiled.contains_key(vw.as_str()) {
                // MXFP4 V: reuse already-quantized h-width activation (same packed/scales as Q/K).
                let mxfp4 = self.mxfp4_gemm.as_ref().unwrap();
                let packed = self.mxfp4_act_packed.as_ref().unwrap();
                let scales = self.mxfp4_act_scales.as_ref().unwrap();
                if !h_act_quantized {
                    let k_h_pad64 = ((k_h + 63) & !63) as u32;
                    // Ensure batch_normed1 has valid data for all 16 rows.
                    let act_ptr = act_h.device_pointer().cu_deviceptr();
                    let norm1_ptr = self.batch_normed1.device_pointer().cu_deviceptr();
                    if act_ptr != norm1_ptr {
                        for r in 0..m {
                            unsafe {
                                cuda_core::memcpy_dtod_async::<f32>(
                                    norm1_ptr + (r * k_h * 4) as u64,
                                    act_ptr + (r * k_h * 4) as u64,
                                    k_h,
                                    stream,
                                )
                                .expect("mxfp4 V: normed1 -> batch_normed1");
                            }
                        }
                    }
                    mxfp4
                        .quantize_activation(
                            &self.batch_normed1,
                            packed,
                            scales,
                            mxfp4_m_pad,
                            k_h_pad64,
                            m as u32,
                            cu_stream,
                        )
                        .unwrap_or_else(|e| panic!("mxfp4 V quant L{layer}: {e}"));
                }
                let dw_v_mx = self.device_weights_mxfp4_tiled.get(vw.as_str()).unwrap();
                mxfp4
                    .forward(
                        packed,
                        scales,
                        &dw_v_mx.packed,
                        &dw_v_mx.tiled_scales,
                        &self.batch_gemv_v,
                        mxfp4_m_pad,
                        dw_v_mx.n as u32,
                        (dw_v_mx.k / 64) as u32,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 V L{layer}: {e}"));
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            self.batch_v_seqs[r].device_pointer().cu_deviceptr(),
                            self.batch_gemv_v.device_pointer().cu_deviceptr()
                                + (r * kv_dim * 4) as u64,
                            kv_dim,
                            stream,
                        )
                        .expect("batch inner: v_seqs MXFP4 slice");
                    }
                }
            } else if let Some(dw_v) = self.device_weights_q4k.get(vw.as_str()) {
                gemv_q4k_h(&act_h, vw, &self.batch_gemv_v, dw_v.n, dw_v.k_blocks);
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            self.batch_v_seqs[r].device_pointer().cu_deviceptr(),
                            self.batch_gemv_v.device_pointer().cu_deviceptr()
                                + (r * kv_dim * 4) as u64,
                            kv_dim,
                            stream,
                        )
                        .expect("batch inner: v_seqs Q4K slice");
                    }
                }
            } else if let Some(dw_v) = self.device_weights_q6k.get(vw.as_str()) {
                // Q6K V: sequential per-seq GEMVs using graph-safe submit_d2d_arc.
                // batch_q_seqs[r] ([q_dim=hidden] elements) is used as the normed-row
                // input temp; batch_v_seqs[r] receives the output directly.
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            self.batch_q_seqs[r].device_pointer().cu_deviceptr(),
                            act_h.device_pointer().cu_deviceptr() + (r * k_h * 4) as u64,
                            k_h,
                            stream,
                        )
                        .expect("batch inner: Q6K V normed row copy");
                    }
                    if let Some(ref oxide_q6k) = self.oxide_q6k_gemv {
                        oxide_q6k
                            .submit_d2d_arc_on(
                                &self.batch_q_seqs[r],
                                &dw_v.tensor,
                                &self.batch_v_seqs[r],
                                dw_v.n,
                                dw_v.k_blocks,
                                cu_stream,
                            )
                            .expect("batch inner: Q6K V GEMV");
                    } else {
                        panic!("batch inner: oxide_q6k_gemv required for Q6K V path");
                    }
                }
            } else {
                panic!("batch inner: v_proj {} not in MXFP4, Q4K, or Q6K maps", vw);
            }

            // Q projection: MXFP4 tensor-core or Q4K stream-K.
            if has_mxfp4_q && h_act_quantized {
                let mxfp4 = self.mxfp4_gemm.as_ref().unwrap();
                let packed = self.mxfp4_act_packed.as_ref().unwrap();
                let scales = self.mxfp4_act_scales.as_ref().unwrap();
                let dw_q_mx = self.device_weights_mxfp4_tiled.get(qw.as_str()).unwrap();
                mxfp4
                    .forward(
                        packed,
                        scales,
                        &dw_q_mx.packed,
                        &dw_q_mx.tiled_scales,
                        &self.batch_gemv_q,
                        mxfp4_m_pad,
                        dw_q_mx.n as u32,
                        (dw_q_mx.k / 64) as u32,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 Q L{layer}: {e}"));
            } else if let Some(dq) = dw_q.as_ref() {
                gemv_q4k_h(&act_h, qw, &self.batch_gemv_q, dq.n, dq.k_blocks);
            } else {
                panic!("batch inner: q_proj {qw} not in MXFP4 or Q4K");
            }

            // K projection: MXFP4 tensor-core or Q4K stream-K.
            if has_mxfp4_k && h_act_quantized {
                let mxfp4 = self.mxfp4_gemm.as_ref().unwrap();
                let packed = self.mxfp4_act_packed.as_ref().unwrap();
                let scales = self.mxfp4_act_scales.as_ref().unwrap();
                let dw_k_mx = self.device_weights_mxfp4_tiled.get(kw.as_str()).unwrap();
                mxfp4
                    .forward(
                        packed,
                        scales,
                        &dw_k_mx.packed,
                        &dw_k_mx.tiled_scales,
                        &self.batch_gemv_k,
                        mxfp4_m_pad,
                        dw_k_mx.n as u32,
                        (dw_k_mx.k / 64) as u32,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 K L{layer}: {e}"));
            } else if let Some(dk) = dw_k.as_ref() {
                gemv_q4k_h(&act_h, kw, &self.batch_gemv_k, dk.n, dk.k_blocks);
            } else {
                panic!("batch inner: k_proj {kw} not in MXFP4 or Q4K");
            }

            // -- Per-sequence D->D slice, RoPE, and stable copy -----------------
            for r in 0..m {
                // Slice Q and K rows from batch outputs into per-seq tensors.
                // (batch_q_seqs[r] may have been overwritten by Q6K V path above -- OK,
                //  we overwrite it here with the correct Q slice.)
                unsafe {
                    cuda_core::memcpy_dtod_async::<f32>(
                        self.batch_q_seqs[r].device_pointer().cu_deviceptr(),
                        self.batch_gemv_q.device_pointer().cu_deviceptr() + (r * q_dim * 4) as u64,
                        q_dim,
                        stream,
                    )
                    .expect("batch inner: q_seqs slice");
                    cuda_core::memcpy_dtod_async::<f32>(
                        self.batch_k_seqs[r].device_pointer().cu_deviceptr(),
                        self.batch_gemv_k.device_pointer().cu_deviceptr() + (r * kv_dim * 4) as u64,
                        kv_dim,
                        stream,
                    )
                    .expect("batch inner: k_seqs slice");
                }

                // Apply RoPE to Q and K for sequence r. Graph-stable path uses
                // the one-row cos/sin buffers gathered once per step (position
                // read from d_positions at execution time); all sequences share
                // the same position (synchronised batch -- graph gate).
                let q_rope_tmp = if rope_graph {
                    self.cutile_rope
                        .forward_device_scratch_graph(
                            &self.batch_q_seqs[r],
                            n_heads,
                            head_dim,
                            &self.d_rope_cos_row,
                            &self.d_rope_sin_row,
                            &mut self.q_rope_scratch.borrow_mut(),
                            stream,
                        )
                        .expect("batch inner: Q RoPE (graph rows)")
                } else {
                    let pos_r = [positions[r]];
                    self.cutile_rope
                        .forward_device_scratch(
                            &self.batch_q_seqs[r],
                            &pos_r,
                            1,
                            n_heads,
                            head_dim,
                            cfg.rope_theta,
                            &mut self.q_rope_scratch.borrow_mut(),
                            stream,
                        )
                        .expect("batch inner: Q RoPE")
                };
                let k_rope_tmp = if rope_graph {
                    self.cutile_rope
                        .forward_device_scratch_graph(
                            &self.batch_k_seqs[r],
                            n_kv_heads,
                            head_dim,
                            &self.d_rope_cos_row,
                            &self.d_rope_sin_row,
                            &mut self.k_rope_scratch.borrow_mut(),
                            stream,
                        )
                        .expect("batch inner: K RoPE (graph rows)")
                } else {
                    let pos_r = [positions[r]];
                    self.cutile_rope
                        .forward_device_scratch(
                            &self.batch_k_seqs[r],
                            &pos_r,
                            1,
                            n_kv_heads,
                            head_dim,
                            cfg.rope_theta,
                            &mut self.k_rope_scratch.borrow_mut(),
                            stream,
                        )
                        .expect("batch inner: K RoPE")
                };

                // D->D copy to stable pre-allocated tensors (fixed device ptrs for graph).
                unsafe {
                    cuda_core::memcpy_dtod_async::<f32>(
                        self.batch_q_rot[r].device_pointer().cu_deviceptr(),
                        q_rope_tmp.device_pointer().cu_deviceptr(),
                        q_dim,
                        stream,
                    )
                    .expect("batch inner: q_rot stable copy");
                    cuda_core::memcpy_dtod_async::<f32>(
                        self.batch_k_rot[r].device_pointer().cu_deviceptr(),
                        k_rope_tmp.device_pointer().cu_deviceptr(),
                        kv_dim,
                        stream,
                    )
                    .expect("batch inner: k_rot stable copy");
                }
            }

            // -- KV scatter-write: M sequential single-seq writes (graph-stable) --
            // The per-sequence KV cache device pointers are baked into the scatter-write
            // kernel nodes at capture time. They remain valid as long as the SAME KV
            // cache objects are used (checked by the pointer validation in the outer wrapper).
            for r in 0..m {
                let (k_base, v_base) = kv_caches[r].kv_device_base_ptrs(layer);
                self.kv_scatter_write
                    .copy_with_device_offset(
                        self.batch_k_rot[r].device_pointer().cu_deviceptr(),
                        k_base,
                        write_off_ptr,
                        kv_dim_u32,
                        cu_stream,
                    )
                    .expect("batch inner: scatter K seq");
                self.kv_scatter_write
                    .copy_with_device_offset(
                        self.batch_v_seqs[r].device_pointer().cu_deviceptr(),
                        v_base,
                        write_off_ptr,
                        kv_dim_u32,
                        cu_stream,
                    )
                    .expect("batch inner: scatter V seq");
                // mark_host_stale() is a host-side call -- handled by outer wrapper
                // after graph launch to avoid advancing seq_len 32x during capture.
            }

            // -- Attention: batch (single kernel) or sequential fallback -----------
            let kv_len_after = kv_caches[0].seq_len() + 1; // same for all (synchronized)
            let scale = 1.0_f32 / (head_dim as f32).sqrt();

            // Concatenate Q-rot into batch_oproj_in (also serves as Q batch buffer).
            for r in 0..m {
                unsafe {
                    cuda_core::memcpy_dtod_async::<f32>(
                        self.batch_oproj_in.device_pointer().cu_deviceptr()
                            + (r * q_dim * 4) as u64,
                        self.batch_q_rot[r].device_pointer().cu_deviceptr(),
                        q_dim,
                        stream,
                    )
                    .expect("batch inner: q_rot to oproj_in");
                }
            }

            // K/V cache base pointers for this layer (filled before graph capture,
            // stored in batch_attn_all_{k,v}_ptrs at offset layer * m * 8).
            let layer_k_ptrs_dev = self.batch_attn_all_k_ptrs + (layer * m * 8) as u64;
            let layer_v_ptrs_dev = self.batch_attn_all_v_ptrs + (layer * m * 8) as u64;

            let used_batch_attn = if let Some(ref oda) = self.oxide_decode_attn {
                if oda.has_batch() && self.batch_attn_all_k_ptrs != 0 {
                    // Q is already concatenated in batch_oproj_in at stride q_dim.
                    // Reuse batch_gemv_q as the flat output buffer [m * q_dim].
                    let batch_q_flat = &self.batch_oproj_in;
                    let batch_out_flat = &self.batch_gemv_q;
                    oda.forward_batch_graph_d2d(
                        batch_out_flat,
                        batch_q_flat,
                        layer_k_ptrs_dev,
                        layer_v_ptrs_dev,
                        self.batch_attn_kv_lens_dev,
                        m,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                    )
                    .expect("batch inner: batch attention");
                    // Scatter batch output into stable per-seq attn_out[r] tensors.
                    for r in 0..m {
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                self.batch_attn_out[r].device_pointer().cu_deviceptr(),
                                batch_out_flat.device_pointer().cu_deviceptr()
                                    + (r * q_dim * 4) as u64,
                                q_dim,
                                stream,
                            )
                            .expect("batch inner: scatter attn_out");
                        }
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !used_batch_attn {
                for r in 0..m {
                    let (k_base, v_base) = kv_caches[r].kv_device_base_ptrs(layer);
                    if let Some(ref oda) = self.oxide_decode_attn {
                        let attn_out = &self.batch_attn_out[r];
                        oda.forward_kpar_d2d_ptrs(
                            attn_out,
                            &self.batch_q_rot[r],
                            k_base,
                            v_base,
                            &self.d_kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            scale,
                        )
                        .expect("batch inner: kpar attention");
                    } else {
                        // cuTile fallback: whole-tensor pointers (see the
                        // pooled-run limitation note at the other fallback).
                        let (k_full, v_full) = kv_caches[r]
                            .kv_device_tensors(layer)
                            .expect("f16 pools require the oxide attention kernels");
                        let attn_out = &self.batch_attn_out[r];
                        let _ = self
                            .flash_attn
                            .decode_attention_device_scratch(
                                &self.batch_q_rot[r],
                                &k_full,
                                &v_full,
                                kv_len_after,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                scale,
                                stream,
                                &mut self.attn_out_scratch.borrow_mut(),
                            )
                            .expect("batch inner: cutile attention");
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                attn_out.device_pointer().cu_deviceptr(),
                                self.attn_out_scratch
                                    .borrow()
                                    .as_ref()
                                    .unwrap()
                                    .device_pointer()
                                    .cu_deviceptr(),
                                q_dim,
                                stream,
                            )
                            .expect("batch inner: attn_out copy");
                        }
                    }
                }
            }

            // Note: advance_host_seq_len is a host-side call and is NOT captured in the
            // CUDA graph. It is called ONCE per step by forward_batch_decode_with_graph
            // after the graph launch, not per-layer here.

            // -- Concatenate attn outputs -> batch_oproj_in ---------------------
            for r in 0..m {
                unsafe {
                    cuda_core::memcpy_dtod_async::<f32>(
                        self.batch_oproj_in.device_pointer().cu_deviceptr()
                            + (r * self.q_pad * 4) as u64,
                        self.batch_attn_out[r].device_pointer().cu_deviceptr(),
                        q_dim,
                        stream,
                    )
                    .expect("batch inner: attn_out concat");
                }
            }

            // -- O-projection dispatch -----------------------------------------
            let dw_o = self.device_weights_q4k.get(ow.as_str());
            let k_o = if let Some(dw) = dw_o.as_ref() {
                dw.k_blocks * 256
            } else if let Some(dw_mx) = self.device_weights_mxfp4_tiled.get(ow.as_str()) {
                dw_mx.k
            } else {
                q_dim // fallback: q_dim is the input width for o_proj
            };
            // MXFP4 path: quantize batch_oproj_in [mb * q_pad] (rows 0..m valid),
            // then tensor-core GEMM. Requires q_pad == k_o (no stride gap); if not,
            // fall back to Q4K compact path.
            let use_mxfp4_o = mxfp4_active
                && self.q_pad == k_o   // contiguous rows (no stride gap)
                && self.device_weights_mxfp4_tiled.contains_key(ow.as_str());
            if use_mxfp4_o {
                let mxfp4 = self.mxfp4_gemm.as_ref().unwrap();
                let packed = self.mxfp4_act_packed.as_ref().unwrap();
                let scales = self.mxfp4_act_scales.as_ref().unwrap();
                let k_o_pad64 = ((k_o + 63) & !63) as u32;
                // batch_oproj_in is [mb * q_pad] = [16 * q_dim]; rows m..15 are
                // stale. They never reach the GEMM output consumers, but the
                // shared tile-max scale WOULD be poisoned by them without m_valid.
                mxfp4
                    .quantize_activation(
                        &self.batch_oproj_in,
                        packed,
                        scales,
                        mxfp4_m_pad,
                        k_o_pad64,
                        m as u32,
                        cu_stream,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 O quant L{layer}: {e}"));
                let dw_o_mx = self.device_weights_mxfp4_tiled.get(ow.as_str()).unwrap();
                mxfp4
                    .forward(
                        packed,
                        scales,
                        &dw_o_mx.packed,
                        &dw_o_mx.tiled_scales,
                        &self.batch_gemv_o,
                        mxfp4_m_pad,
                        dw_o_mx.n as u32,
                        (dw_o_mx.k / 64) as u32,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 O L{layer}: {e}"));
            } else {
                // Q4K path (compact if q_pad != k_o).
                let act_o = if self.q_pad == k_o {
                    self.batch_oproj_in.clone()
                } else {
                    let compact = self.batch_gemv_q.clone();
                    for r in 0..m {
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                compact.device_pointer().cu_deviceptr() + (r * k_o * 4) as u64,
                                self.batch_oproj_in.device_pointer().cu_deviceptr()
                                    + (r * self.q_pad * 4) as u64,
                                k_o,
                                stream,
                            )
                            .expect("batch inner: oproj compact");
                        }
                    }
                    compact
                };
                if let Some(dw) = dw_o.as_ref() {
                    gemv_q4k_h(&act_o, ow, &self.batch_gemv_o, dw.n, dw.k_blocks);
                } else {
                    panic!("batch inner: o_proj {ow} not in MXFP4 or Q4K");
                }
            }

            // -- Post-attention residual add ------------------------------------
            hidden_dev = self.add_device_scratch(
                &hidden_dev,
                &self.batch_gemv_o,
                m * self.h_pad,
                &mut self.batch_post_attn_add_scratch.borrow_mut(),
            );

            // -- Post-attention RMSNorm ----------------------------------------
            let post_ln_dev = self.norm_weights.get(post_ln).expect("post_layernorm");
            let normed2 = self
                .cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    hidden_dev.clone(),
                    post_ln_dev,
                    m,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                    &mut self.batch_post_attn_norm_scratch.borrow_mut(),
                )
                .expect("batch post-attn RMSNorm");

            // Compact normed2 for gate/up GEMV (same k as Q/K/V).
            let dw_gate = self.device_weights_q4k.get(gate_w.as_str());
            let k_g = if let Some(dw) = dw_gate.as_ref() {
                dw.k_blocks * 256
            } else if let Some(dw_mx) = self.device_weights_mxfp4_tiled.get(gate_w.as_str()) {
                dw_mx.k
            } else {
                h // fallback: gate uses hidden_size input
            };
            let act_g = if self.h_pad == k_g {
                normed2.clone()
            } else {
                let compact = self.batch_normed2.clone();
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            compact.device_pointer().cu_deviceptr() + (r * k_g * 4) as u64,
                            normed2.device_pointer().cu_deviceptr() + (r * self.h_pad * 4) as u64,
                            k_g,
                            stream,
                        )
                        .expect("batch inner: normed2 compact");
                    }
                }
                compact
            };

            // -- gate/up dispatch -----------------------------------------------
            let dw_up = self.device_weights_q4k.get(up_w.as_str());
            let use_mxfp4_gateup = mxfp4_active
                && self
                    .device_weights_mxfp4_tiled
                    .contains_key(gate_w.as_str())
                && self.device_weights_mxfp4_tiled.contains_key(up_w.as_str());
            if use_mxfp4_gateup {
                // Ensure batch_normed2 has valid data for m_pad=16 rows.
                // When h_pad == k_g, act_g is normed2 (m rows only); copy into batch_normed2.
                // When h_pad != k_g, act_g IS batch_normed2 (already compacted).
                let act_g_ptr = act_g.device_pointer().cu_deviceptr();
                let norm2_ptr = self.batch_normed2.device_pointer().cu_deviceptr();
                if act_g_ptr != norm2_ptr {
                    for r in 0..m {
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                norm2_ptr + (r * k_g * 4) as u64,
                                act_g_ptr + (r * k_g * 4) as u64,
                                k_g,
                                stream,
                            )
                            .expect("mxfp4 gateup: normed2 -> batch_normed2");
                        }
                    }
                }
                let mxfp4 = self.mxfp4_gemm.as_ref().unwrap();
                let packed = self.mxfp4_act_packed.as_ref().unwrap();
                let scales = self.mxfp4_act_scales.as_ref().unwrap();
                let k_g_pad64 = ((k_g + 63) & !63) as u32;
                mxfp4
                    .quantize_activation(
                        &self.batch_normed2,
                        packed,
                        scales,
                        mxfp4_m_pad,
                        k_g_pad64,
                        m as u32,
                        cu_stream,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 gateup quant L{layer}: {e}"));
                let dw_gate_mx = self
                    .device_weights_mxfp4_tiled
                    .get(gate_w.as_str())
                    .unwrap();
                mxfp4
                    .forward(
                        packed,
                        scales,
                        &dw_gate_mx.packed,
                        &dw_gate_mx.tiled_scales,
                        &self.batch_gemv_gate,
                        mxfp4_m_pad,
                        dw_gate_mx.n as u32,
                        (dw_gate_mx.k / 64) as u32,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 gate L{layer}: {e}"));
                let dw_up_mx = self.device_weights_mxfp4_tiled.get(up_w.as_str()).unwrap();
                mxfp4
                    .forward(
                        packed,
                        scales,
                        &dw_up_mx.packed,
                        &dw_up_mx.tiled_scales,
                        &self.batch_gemv_up,
                        mxfp4_m_pad,
                        dw_up_mx.n as u32,
                        (dw_up_mx.k / 64) as u32,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 up L{layer}: {e}"));
            } else if let (Some(dg), Some(du)) = (dw_gate.as_ref(), dw_up.as_ref()) {
                gemv_q4k_h(&act_g, gate_w, &self.batch_gemv_gate, dg.n, dg.k_blocks);
                gemv_q4k_h(&act_g, up_w, &self.batch_gemv_up, du.n, du.k_blocks);
            } else {
                panic!("batch inner: gate/up proj not in MXFP4 or Q4K for layer {layer}");
            }

            // -- SiLU(gate) x up -----------------------------------------------
            let silu_out = self
                .cutile_elementwise
                .silu_mul_device_scratch(
                    &self.batch_gemv_gate,
                    &self.batch_gemv_up,
                    m,
                    inter,
                    &mut self.batch_silu_out_scratch.borrow_mut(),
                    &stream,
                )
                .expect("batch inner: SiLU-mul");

            // -- Down projection dispatch (inter -> h): MXFP4 / Q4K / Q6K ------
            // silu_out points to batch_silu_out_scratch [mb * inter_rounded] (mb=16).
            // Rows 0..m have valid gate*up data; rows m..mb are stale (unused).
            let use_mxfp4_down = mxfp4_active
                && self
                    .device_weights_mxfp4_tiled
                    .contains_key(down_w.as_str());
            if use_mxfp4_down {
                let mxfp4 = self.mxfp4_gemm.as_ref().unwrap();
                let packed = self.mxfp4_act_packed.as_ref().unwrap();
                let scales = self.mxfp4_act_scales.as_ref().unwrap();
                // inter must be multiple of 64 (holds for all standard LLaMA/Qwen models).
                let inter_pad64 = ((inter + 63) & !63) as u32;
                // silu_out holds only m*inter elements (m < 16): m_valid both
                // masks the scale and stops the kernel from reading past the
                // end of the tensor (the old all-NaN-at-M=4 OOB read).
                mxfp4
                    .quantize_activation(
                        &silu_out,
                        packed,
                        scales,
                        mxfp4_m_pad,
                        inter_pad64,
                        m as u32,
                        cu_stream,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 down quant L{layer}: {e}"));
                let dw_down_mx = self
                    .device_weights_mxfp4_tiled
                    .get(down_w.as_str())
                    .unwrap();
                mxfp4
                    .forward(
                        packed,
                        scales,
                        &dw_down_mx.packed,
                        &dw_down_mx.tiled_scales,
                        &self.batch_gemv_down,
                        mxfp4_m_pad,
                        dw_down_mx.n as u32,
                        (dw_down_mx.k / 64) as u32,
                    )
                    .unwrap_or_else(|e| panic!("mxfp4 down L{layer}: {e}"));
            } else if let Some(dw_down) = self.device_weights_q4k.get(down_w.as_str()) {
                // Q4K down_proj: use batch GEMV.
                let k_down = dw_down.k_blocks * 256;
                let act_down = if silu_out.size() == m * k_down {
                    silu_out
                } else if let Some(ref compact_buf) = self.batch_down_compact {
                    for r in 0..m {
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                compact_buf.device_pointer().cu_deviceptr()
                                    + (r * k_down * 4) as u64,
                                silu_out.device_pointer().cu_deviceptr() + (r * inter * 4) as u64,
                                k_down,
                                stream,
                            )
                            .expect("batch inner: down Q4K compact");
                        }
                    }
                    compact_buf.clone()
                } else {
                    silu_out
                };
                let ox_down = oxide.expect("batch inner: oxide Q4K required for Q4K down path");
                if ox_down.has_streamk_batch() {
                    ox_down
                        .forward_streamk_batch_d2d_into(
                            &act_down,
                            &dw_down.tensor,
                            m,
                            dw_down.n,
                            dw_down.k_blocks,
                            &self.batch_q8_qs_i,
                            &self.batch_q8_ds_i,
                            &self.batch_gemv_down,
                        )
                        .expect("batch inner: down Q4K stream-K GEMM");
                } else if ox_down.has_mma_batch() {
                    ox_down
                        .forward_mma_batch_d2d_into(
                            &act_down,
                            &dw_down.tensor,
                            m,
                            dw_down.n,
                            dw_down.k_blocks,
                            &self.batch_q8_qs_i,
                            &self.batch_q8_ds_i,
                            &self.batch_gemv_down,
                        )
                        .expect("batch inner: down Q4K MMA GEMM");
                } else {
                    ox_down
                        .forward_sm120_batch_d2d_into(
                            &act_down,
                            &dw_down.tensor,
                            m,
                            dw_down.n,
                            dw_down.k_blocks,
                            &self.batch_q8_qs_i,
                            &self.batch_q8_ds_i,
                            &self.batch_gemv_down,
                        )
                        .expect("batch inner: down Q4K GEMV");
                }
            } else if let Some(dw_down) = self.device_weights_q6k.get(down_w.as_str()) {
                // Q6K down_proj (Q4_K_M models).
                let h_out = dw_down.n;
                let k_down = dw_down.k_blocks * Q6K_QK;
                let oxide_q6k = self
                    .oxide_q6k_gemv
                    .as_ref()
                    .expect("batch inner: oxide_q6k_gemv required for Q6K down path");
                if m > 1 && oxide_q6k.has_sm120_batch() && silu_out.size() == m * k_down {
                    oxide_q6k
                        .forward_sm120_batch_d2d_into(
                            &silu_out,
                            &dw_down.tensor,
                            &self.batch_gemv_down,
                            h_out,
                            dw_down.k_blocks,
                            m,
                            cu_stream,
                        )
                        .expect("batch inner: Q6K batch down_proj GEMV");
                } else {
                    for r in 0..m {
                        let copy_len = k_down.min(inter);
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                self.batch_silu_row_bufs[r].device_pointer().cu_deviceptr(),
                                silu_out.device_pointer().cu_deviceptr() + (r * inter * 4) as u64,
                                copy_len,
                                stream,
                            )
                            .expect("batch inner: Q6K silu row D->D");
                        }
                        oxide_q6k
                            .submit_d2d_arc_on(
                                &self.batch_silu_row_bufs[r],
                                &dw_down.tensor,
                                &self.batch_q_seqs[0],
                                h_out,
                                dw_down.k_blocks,
                                cu_stream,
                            )
                            .expect("batch inner: Q6K down_proj GEMV");
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                self.batch_gemv_down.device_pointer().cu_deviceptr()
                                    + (r * h_out * 4) as u64,
                                self.batch_q_seqs[0].device_pointer().cu_deviceptr(),
                                h_out,
                                stream,
                            )
                            .expect("batch inner: Q6K down_proj concat");
                        }
                    }
                }
            } else {
                panic!("batch inner: down_proj weight {down_w} not found in Q4K or Q6K maps");
            }

            // -- FFN residual add -----------------------------------------------
            hidden_dev = self.add_device_scratch(
                &hidden_dev,
                &self.batch_gemv_down,
                m * self.h_pad,
                &mut self.batch_ffn_add_scratch.borrow_mut(),
            );
        }

        // Layer loop done -- `hidden_dev` is the final residual add output.
        // Store it into batch_hidden so the caller can read it after graph launch.
        // D->D copy only if it's not already at batch_hidden's address.
        let dst_ptr = self.batch_hidden.device_pointer().cu_deviceptr();
        let src_ptr = hidden_dev.device_pointer().cu_deviceptr();
        if src_ptr != dst_ptr {
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(dst_ptr, src_ptr, m * self.h_pad, stream)
                    .expect("batch inner: final hidden copy");
            }
        }
        // batch_hidden now holds the layer-loop output; caller applies final norm + lm_head.
    }

    /// Inner body for the MXFP4 batch CUDA graph: MXFP4 tensor-core GEMM unconditionally
    /// for Q/K/O/gate/up projections. V stays Q4K, down stays Q6K.
    ///
    /// Eligibility must be verified by the caller (mxfp4_eligible_for_batch_graph()).
    /// Called exclusively between cuStreamBeginCapture and cuStreamEndCapture to bake
    /// MXFP4 kernel launches into the CUDA graph with no runtime branching.
    fn forward_batch_mxfp4_inner_graph(
        &self,
        m: usize,
        positions: &[u32],
        kv_caches: &mut [CutileKvCache],
    ) {
        // Delegates to the shared inner graph with use_mxfp4=true.
        // At capture time, mxfp4_active = true, so all Q/K/O/gate/up dispatch uses
        // MXFP4 tensor cores. The captured graph nodes are MXFP4-only (no dp4a fallback).
        self.forward_batch_decode_inner_graph(m, positions, kv_caches, true);
    }

    /// MXFP4 batch CUDA graph: captures forward_batch_mxfp4_inner_graph once,
    /// replays on subsequent calls. Uses a separate graph cache from the dp4a path.
    ///
    /// Returns None if MXFP4 is not eligible (caller falls back to dp4a graph).
    fn forward_batch_mxfp4_with_graph(
        &self,
        embeddings: &[Vec<f32>],
        positions: &[u32],
        qweights: &QuantizedWeights,
        kv_caches: &mut [CutileKvCache],
    ) -> Option<Vec<Vec<f32>>> {
        if !self.mxfp4_eligible_for_batch_graph() {
            return None;
        }
        let m = embeddings.len();
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();

        let kv_write_off = kv_caches[0].seq_len() as i32;
        let kv_len_bits: f32 = f32::from_bits((kv_write_off + 1) as u32);
        let pos_bits: f32 = f32::from_bits(positions[0]);

        // H->D: upload M embeddings and decode scalars.
        for (r, emb) in embeddings.iter().enumerate() {
            let src: Vec<f32> = if self.h_pad == h {
                emb.to_vec()
            } else {
                let mut v = vec![0.0f32; self.h_pad];
                v[..h].copy_from_slice(&emb[..h]);
                v
            };
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    self.d_embed_batch[r].device_pointer().cu_deviceptr(),
                    src.as_ptr(),
                    self.h_pad,
                    stream,
                )
                .expect("mxfp4 batch graph: d_embed_batch H->D");
            }
        }
        for (r, _emb) in embeddings.iter().enumerate() {
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    self.batch_hidden.device_pointer().cu_deviceptr() + (r * self.h_pad * 4) as u64,
                    self.d_embed_batch[r].device_pointer().cu_deviceptr(),
                    self.h_pad,
                    stream,
                )
                .expect("mxfp4 batch graph: embedding concat D->D");
            }
        }
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                self.d_kv_len.device_pointer().cu_deviceptr(),
                &kv_len_bits as *const f32,
                1,
                stream,
            )
            .expect("mxfp4 batch graph: d_kv_len H->D");
            cuda_core::memcpy_htod_async::<f32>(
                self.d_positions.device_pointer().cu_deviceptr(),
                &pos_bits as *const f32,
                1,
                stream,
            )
            .expect("mxfp4 batch graph: d_positions H->D");
            cuda_core::memcpy_htod_async::<i32>(
                self.d_kv_write_offset.device_pointer().cu_deviceptr(),
                &kv_write_off as *const i32,
                1,
                stream,
            )
            .expect("mxfp4 batch graph: d_kv_write_offset H->D");
        }
        if self.batch_attn_kv_lens_dev != 0 {
            let kv_len_after = kv_write_off + 1;
            let kv_lens: Vec<i32> = (0..m).map(|_| kv_len_after).collect();
            unsafe {
                cuda_core::sys::cuMemcpyHtoDAsync_v2(
                    self.batch_attn_kv_lens_dev,
                    kv_lens.as_ptr() as *const std::ffi::c_void,
                    m * 4,
                    cu_stream,
                );
            }
        }

        let mut graph_cache = self.cached_mxfp4_batch_graph.borrow_mut();

        // Validate KV-cache device pointers before replay.
        {
            let need_invalidate = match *graph_cache {
                Some(ref dg) => {
                    if dg.m != m {
                        eprintln!(
                            "[mxfp4_graph] batch size changed ({} -> {m}) -- re-capturing",
                            dg.m
                        );
                        true
                    } else {
                        !(0..cfg.num_layers).all(|l| {
                            (0..m).all(|r| {
                                let (k, v) = kv_caches[r].kv_device_base_ptrs(l);
                                k == dg.captured_k_ptrs[l][r]
                                    && v == dg.captured_v_ptrs[l][r]
                            })
                        }) || (0..m).any(|r| kv_caches[r].capacity_gen()
                            != dg.captured_capacity_gens[r])
                    }
                }
                None => false,
            };
            if need_invalidate {
                eprintln!("[mxfp4_graph] KV cache ptrs changed -- re-capturing");
                *graph_cache = None;
            }
        }

        if let Some(ref decode_graph) = *graph_cache {
            // Subsequent steps: plain replay. kv_lens for the batch attention
            // are read from batch_attn_kv_lens_dev (H->D above), the KV write
            // offset from d_kv_write_offset, and the RoPE cos/sin row is
            // re-gathered from d_positions -- all at execution time.
            unsafe {
                cuda_core::sys::cuGraphLaunch(decode_graph.cu_exec, cu_stream);
            }
            unsafe {
                stream.synchronize().expect("mxfp4 batch graph sync");
            }
            drop(graph_cache);
        } else {
            // First call: fill K/V ptr arrays, then capture MXFP4 graph.
            if self.batch_attn_all_k_ptrs != 0 {
                for l in 0..cfg.num_layers {
                    let k_ptrs: Vec<u64> = (0..m)
                        .map(|r| {
                            kv_caches[r].kv_device_base_ptrs(l).0
                        })
                        .collect();
                    let v_ptrs: Vec<u64> = (0..m)
                        .map(|r| {
                            kv_caches[r].kv_device_base_ptrs(l).1
                        })
                        .collect();
                    unsafe {
                        cuda_core::sys::cuMemcpyHtoD_v2(
                            self.batch_attn_all_k_ptrs + (l * m * 8) as u64,
                            k_ptrs.as_ptr() as *const std::ffi::c_void,
                            m * 8,
                        );
                        cuda_core::sys::cuMemcpyHtoD_v2(
                            self.batch_attn_all_v_ptrs + (l * m * 8) as u64,
                            v_ptrs.as_ptr() as *const std::ffi::c_void,
                            m * 8,
                        );
                    }
                }
            }

            // Pre-size batch scratch tensors before capture.
            // sum_t/scale_t must be exact-m sized too: the size checks in
            // forward_device_fused_scratch realloc on mismatch, which is
            // illegal inside graph capture (DriverError 900).
            {
                const SILU_B: usize = 32;
                let inter = cfg.intermediate_size;
                let inter_pad = inter.div_ceil(SILU_B) * SILU_B;
                let h_pad = self.h_pad;
                let alloc_flat = |n: usize| -> Arc<Tensor<f32>> {
                    Arc::new(
                        api::zeros::<f32>(&[n])
                            .sync_on(stream)
                            .expect("mxfp4 batch_graph: scratch pre-size"),
                    )
                };
                for s in [
                    &self.batch_pre_attn_norm_scratch,
                    &self.batch_post_attn_norm_scratch,
                    &self.batch_final_norm_scratch,
                ] {
                    let mut s = s.borrow_mut();
                    s.sum_t = Some(alloc_flat(m));
                    s.scale_t = Some(alloc_flat(m));
                    s.out_t = Some(alloc_flat(m * h_pad));
                }
                // add_device_scratch has the same exact-size check.
                *self.batch_post_attn_add_scratch.borrow_mut() = Some(alloc_flat(m * h_pad));
                *self.batch_ffn_add_scratch.borrow_mut() = Some(alloc_flat(m * h_pad));
                *self.batch_silu_out_scratch.borrow_mut() = Some(alloc_flat(m * inter_pad));
                // attn-out pad buffer (see ensure_attn_pad_buf): the padding
                // path allocates, which is illegal during capture.
                self.ensure_attn_pad_buf(m);
            }

            self.quiesce_retirement_before_capture(&stream);
            let relaxed = cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
            unsafe {
                stream
                    .begin_capture(relaxed)
                    .expect("mxfp4 batch graph: begin_capture");
            }

            // Capture MXFP4 path (use_mxfp4=true). All Q/K/O/gate/up projections use
            // mxfp4_quantize_activation_tiled + mxf4_batch_gemm_tiled kernel nodes.
            self.forward_batch_mxfp4_inner_graph(m, positions, kv_caches);

            let cu_graph = unsafe {
                stream
                    .end_capture()
                    .expect("mxfp4 batch graph: end_capture")
            };

            let mut cu_exec_uninit = std::mem::MaybeUninit::<cuda_core::sys::CUgraphExec>::uninit();
            unsafe {
                cuda_core::sys::cuGraphInstantiateWithFlags(
                    cu_exec_uninit.as_mut_ptr(),
                    cu_graph,
                    0,
                );
            }
            let cu_exec = unsafe { cu_exec_uninit.assume_init() };
            // Pre-stage the graph on the device: cuGraphUpload moves upload
            // work out of cuGraphLaunch (the ~930-node decode graph's launch
            // was 122-139us of serialized host time per step, nsys 2026-10-29).
            let rc_up = unsafe { cuda_core::sys::cuGraphUpload(cu_exec, cu_stream) };
            if rc_up != 0 {
                eprintln!("[graph] cuGraphUpload rc={rc_up} (continuing; first launch uploads)");
            }

            let captured_k_ptrs: Vec<Vec<u64>> = (0..cfg.num_layers)
                .map(|l| {
                    (0..m)
                        .map(|r| {
                            kv_caches[r].kv_device_base_ptrs(l).0
                        })
                        .collect()
                })
                .collect();
            let captured_v_ptrs: Vec<Vec<u64>> = (0..cfg.num_layers)
                .map(|l| {
                    (0..m)
                        .map(|r| {
                            kv_caches[r].kv_device_base_ptrs(l).1
                        })
                        .collect()
                })
                .collect();

            let captured_capacity_gens: Vec<usize> =
                (0..m).map(|r| kv_caches[r].capacity_gen()).collect();
            *graph_cache = Some(BatchDecodeGraph {
                cu_exec,
                cu_graph,
                device: Arc::new(stream.context().device()),
                m,
                captured_k_ptrs,
                captured_v_ptrs,
                captured_capacity_gens,
            });

            unsafe {
                cuda_core::sys::cuGraphLaunch(cu_exec, cu_stream);
            }
            unsafe {
                stream.synchronize().expect("mxfp4 batch graph: first sync");
            }
            drop(graph_cache);
        }

        // Advance KV cache host-side seq_len once per step.
        for kvc in kv_caches.iter_mut().take(m) {
            kvc.advance_host_seq_len(1);
            kvc.mark_host_stale();
        }

        // Outside graph: final norm + lm_head + D->H.
        let final_ln_dev = self
            .norm_weights
            .get("model.norm.weight")
            .expect("model.norm.weight missing");
        let last_dev = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                self.batch_hidden.clone(),
                final_ln_dev,
                m,
                h,
                self.h_pad,
                cfg.layer_norm_eps,
                &mut self.batch_final_norm_scratch.borrow_mut(),
            )
            .expect("mxfp4 batch graph: final RMSNorm");

        let logits_dev = self.lm_head_gemm(&last_dev, m, SLOT_LOGITS);
        let logits_flat = self.download_logits(&logits_dev);
        Some(logits_flat.chunks(vocab).map(|c| c.to_vec()).collect())
    }

    /// CUDA-graph-accelerated batch decode: M synchronised sequences, 1 token each.
    ///
    /// Captures on the first call, replays on subsequent calls.
    /// Before each graph launch the embeddings and decode scalars are written H->D.
    /// After launch, final norm + lm_head + D->H are run outside the graph.
    ///
    /// Falls back to `forward_batch_decode` (no-graph) when:
    ///   - Q4K sm120 batch kernel is unavailable
    ///   - M > max_batch_graph
    ///   - KV caches do not have device KV
    fn forward_batch_decode_with_graph(
        &self,
        embeddings: &[Vec<f32>], // [m][h]
        positions: &[u32],       // [m] -- must all be equal (synchronised)
        qweights: &QuantizedWeights,
        kv_caches: &mut [CutileKvCache],
    ) -> Vec<Vec<f32>> {
        let m = embeddings.len();
        assert!(
            m >= 2 && m <= self.max_batch_graph,
            "batch graph: m={m} must be in [2, {}]",
            self.max_batch_graph
        );

        // Try MXFP4 tensor-core path first: separate graph cache, MXFP4-unconditional
        // inner body. When MXFP4 weights are loaded for all Q4K projections, this path
        // captures a graph with mxfp4_quantize_activation_tiled + mxf4_batch_gemm_tiled
        // nodes (no dp4a fallback nodes). Returns None if ineligible.
        if let Some(result) =
            self.forward_batch_mxfp4_with_graph(embeddings, positions, qweights, kv_caches)
        {
            if !result.is_empty() {
                return result;
            }
            // Empty result means MXFP4 graph update failed; fall through to dp4a.
        }
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();

        // Write offset (same for all M sequences).
        let kv_write_off = kv_caches[0].seq_len() as i32;
        let kv_len_bits: f32 = f32::from_bits((kv_write_off + 1) as u32);
        let pos_bits: f32 = f32::from_bits(positions[0]);

        // -- H->D: upload M embeddings and decode scalars -----------------------
        for (r, emb) in embeddings.iter().enumerate() {
            let src: Vec<f32> = if self.h_pad == h {
                emb.to_vec()
            } else {
                let mut v = vec![0.0f32; self.h_pad];
                v[..h].copy_from_slice(&emb[..h]);
                v
            };
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    self.d_embed_batch[r].device_pointer().cu_deviceptr(),
                    src.as_ptr(),
                    self.h_pad,
                    stream,
                )
                .expect("batch graph: d_embed_batch H->D");
            }
        }
        // Concatenate embeddings into batch_hidden (single H->D copy of M rows).
        // Upload each row separately via D->D within the stream (already uploaded above).
        for (r, _emb) in embeddings.iter().enumerate() {
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    self.batch_hidden.device_pointer().cu_deviceptr() + (r * self.h_pad * 4) as u64,
                    self.d_embed_batch[r].device_pointer().cu_deviceptr(),
                    self.h_pad,
                    stream,
                )
                .expect("batch graph: embedding concat D->D");
            }
        }

        // Update decode scalars (same for all M sequences).
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                self.d_kv_len.device_pointer().cu_deviceptr(),
                &kv_len_bits as *const f32,
                1,
                stream,
            )
            .expect("batch graph: d_kv_len H->D");
            cuda_core::memcpy_htod_async::<f32>(
                self.d_positions.device_pointer().cu_deviceptr(),
                &pos_bits as *const f32,
                1,
                stream,
            )
            .expect("batch graph: d_positions H->D");
            cuda_core::memcpy_htod_async::<i32>(
                self.d_kv_write_offset.device_pointer().cu_deviceptr(),
                &kv_write_off as *const i32,
                1,
                stream,
            )
            .expect("batch graph: d_kv_write_offset H->D");
        }

        // Update kv_len array for oxide_decode_attn_batch kernel.
        // All M sequences are synchronized, so all entries are the same value.
        if self.batch_attn_kv_lens_dev != 0 {
            let kv_len_after = kv_write_off + 1;
            let kv_lens: Vec<i32> = (0..m).map(|_| kv_len_after).collect();
            unsafe {
                cuda_core::sys::cuMemcpyHtoDAsync_v2(
                    self.batch_attn_kv_lens_dev,
                    kv_lens.as_ptr() as *const std::ffi::c_void,
                    m * 4,
                    cu_stream,
                );
            }
        }

        let mut graph_cache = self.cached_batch_graph.borrow_mut();

        // Validate KV-cache device pointers before replay.
        // If they differ (fresh-per-call bench: new cache objects each step),
        // invalidate the cached graph so the else-branch re-captures.
        {
            let need_invalidate = match *graph_cache {
                Some(ref dg) => {
                    if dg.m != m {
                        // Batch size changed: re-capture for new m.
                        eprintln!(
                            "[batch_graph] batch size changed ({} -> {m}) -- re-capturing",
                            dg.m
                        );
                        true
                    } else {
                        !(0..cfg.num_layers).all(|l| {
                            (0..m).all(|r| {
                                let (k, v) = kv_caches[r].kv_device_base_ptrs(l);
                                k == dg.captured_k_ptrs[l][r]
                                    && v == dg.captured_v_ptrs[l][r]
                            })
                        }) || (0..m).any(|r| kv_caches[r].capacity_gen()
                            != dg.captured_capacity_gens[r])
                    }
                }
                None => false,
            };
            if need_invalidate {
                eprintln!("[batch_graph] KV cache ptrs changed -- re-capturing");
                *graph_cache = None;
            }
        }

        if let Some(ref decode_graph) = *graph_cache {
            // -- Subsequent steps: plain replay --------------------------------
            // Per-step scalars are all read from device memory at execution
            // time (batch_attn_kv_lens_dev, d_kv_write_offset, d_positions).
            unsafe {
                cuda_core::sys::cuGraphLaunch(decode_graph.cu_exec, cu_stream);
            }
            unsafe {
                stream.synchronize().expect("batch graph sync");
            }
            drop(graph_cache);
        } else {
            // -- First call: fill per-layer K/V ptr arrays, then capture graph --
            // Upload K/V cache base pointers for all layers to the stable device
            // arrays BEFORE begin_capture.  These pointers are stable (same KV
            // cache objects throughout a generation); they are baked into the
            // captured kernel launch parameters and never updated inside the graph.
            if self.batch_attn_all_k_ptrs != 0 {
                for l in 0..cfg.num_layers {
                    let k_ptrs: Vec<u64> = (0..m)
                        .map(|r| {
                            kv_caches[r].kv_device_base_ptrs(l).0
                        })
                        .collect();
                    let v_ptrs: Vec<u64> = (0..m)
                        .map(|r| {
                            kv_caches[r].kv_device_base_ptrs(l).1
                        })
                        .collect();
                    unsafe {
                        cuda_core::sys::cuMemcpyHtoD_v2(
                            self.batch_attn_all_k_ptrs + (l * m * 8) as u64,
                            k_ptrs.as_ptr() as *const std::ffi::c_void,
                            m * 8,
                        );
                        cuda_core::sys::cuMemcpyHtoD_v2(
                            self.batch_attn_all_v_ptrs + (l * m * 8) as u64,
                            v_ptrs.as_ptr() as *const std::ffi::c_void,
                            m * 8,
                        );
                    }
                }
            }

            // Pre-size batch scratch tensors for seq_len=m before CUDA graph capture.
            // Scratch was pre-allocated for max_batch at construction; the reshape inside
            // forward_device_fused_scratch requires the correct element count, and
            // sum_t/scale_t must be exact-m sized as well (their size checks realloc
            // on mismatch, which is illegal inside capture).  Synchronous
            // alloc is safe here because we are not yet in capture mode.
            {
                const SILU_B: usize = 32;
                let inter = cfg.intermediate_size;
                let inter_pad = inter.div_ceil(SILU_B) * SILU_B;
                let h_pad = self.h_pad;
                let alloc_flat = |n: usize| -> Arc<Tensor<f32>> {
                    Arc::new(
                        api::zeros::<f32>(&[n])
                            .sync_on(stream)
                            .expect("batch_graph: scratch pre-size"),
                    )
                };
                for s in [
                    &self.batch_pre_attn_norm_scratch,
                    &self.batch_post_attn_norm_scratch,
                    &self.batch_final_norm_scratch,
                ] {
                    let mut s = s.borrow_mut();
                    s.sum_t = Some(alloc_flat(m));
                    s.scale_t = Some(alloc_flat(m));
                    s.out_t = Some(alloc_flat(m * h_pad));
                }
                // add_device_scratch has the same exact-size check.
                *self.batch_post_attn_add_scratch.borrow_mut() = Some(alloc_flat(m * h_pad));
                *self.batch_ffn_add_scratch.borrow_mut() = Some(alloc_flat(m * h_pad));
                *self.batch_silu_out_scratch.borrow_mut() = Some(alloc_flat(m * inter_pad));
                // attn-out pad buffer (see ensure_attn_pad_buf): the padding
                // path allocates, which is illegal during capture.
                self.ensure_attn_pad_buf(m);
            }

            self.quiesce_retirement_before_capture(&stream);
            let relaxed = cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
            unsafe {
                stream
                    .begin_capture(relaxed)
                    .expect("batch graph: begin_capture");
            }

            // Capture dp4a path (use_mxfp4=false). MXFP4 is captured in a separate graph
            // via forward_batch_mxfp4_with_graph when MXFP4 weights are eligible.
            self.forward_batch_decode_inner_graph(m, positions, kv_caches, false);

            let cu_graph = unsafe { stream.end_capture().expect("batch graph: end_capture") };

            let mut cu_exec_uninit = std::mem::MaybeUninit::<cuda_core::sys::CUgraphExec>::uninit();
            unsafe {
                cuda_core::sys::cuGraphInstantiateWithFlags(
                    cu_exec_uninit.as_mut_ptr(),
                    cu_graph,
                    0,
                );
            }
            let cu_exec = unsafe { cu_exec_uninit.assume_init() };
            // Pre-stage the graph on the device: cuGraphUpload moves upload
            // work out of cuGraphLaunch (the ~930-node decode graph's launch
            // was 122-139us of serialized host time per step, nsys 2026-10-29).
            let rc_up = unsafe { cuda_core::sys::cuGraphUpload(cu_exec, cu_stream) };
            if rc_up != 0 {
                eprintln!("[graph] cuGraphUpload rc={rc_up} (continuing; first launch uploads)");
            }

            // Record KV cache device pointers so replay can detect staleness.
            let captured_k_ptrs: Vec<Vec<u64>> = (0..cfg.num_layers)
                .map(|l| {
                    (0..m)
                        .map(|r| {
                            kv_caches[r].kv_device_base_ptrs(l).0
                        })
                        .collect()
                })
                .collect();
            let captured_v_ptrs: Vec<Vec<u64>> = (0..cfg.num_layers)
                .map(|l| {
                    (0..m)
                        .map(|r| {
                            kv_caches[r].kv_device_base_ptrs(l).1
                        })
                        .collect()
                })
                .collect();

            let captured_capacity_gens: Vec<usize> =
                (0..m).map(|r| kv_caches[r].capacity_gen()).collect();
            *graph_cache = Some(BatchDecodeGraph {
                cu_exec,
                cu_graph,
                device: Arc::new(stream.context().device()),
                m,
                captured_k_ptrs,
                captured_v_ptrs,
                captured_capacity_gens,
            });

            unsafe {
                cuda_core::sys::cuGraphLaunch(cu_exec, cu_stream);
            }
            unsafe {
                stream.synchronize().expect("batch graph: first sync");
            }
            drop(graph_cache);
        }

        // Advance KV cache host-side seq_len once per step (NOT inside the inner function
        // to avoid running 32x during graph capture).
        for kvc in kv_caches.iter_mut().take(m) {
            kvc.advance_host_seq_len(1);
            kvc.mark_host_stale();
        }

        // -- Outside graph: final norm + lm_head + D->H ------------------------
        let final_ln_dev = self
            .norm_weights
            .get("model.norm.weight")
            .expect("model.norm.weight missing");
        let last_dev = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                self.batch_hidden.clone(),
                final_ln_dev,
                m,
                h,
                self.h_pad,
                cfg.layer_norm_eps,
                &mut self.batch_final_norm_scratch.borrow_mut(),
            )
            .expect("batch graph: final RMSNorm");

        // lm_head: [M, H] -> [M, vocab]  -- run outside graph (allocation OK here)
        let logits_dev = self.lm_head_gemm(&last_dev, m, SLOT_LOGITS);
        let logits_flat = self.download_logits(&logits_dev);
        let rows: Vec<Vec<f32>> = logits_flat.chunks(vocab).take(m).map(|c| c.to_vec()).collect();
        assert_eq!(
            rows.len(),
            m,
            "forward_batch_decode (graph): {} logit rows for m={} (logits_flat len {})",
            rows.len(),
            m,
            logits_flat.len()
        );
        rows
    }

    /// Ensure the ragged-graph device arrays exist (lazy, first eligible
    /// m >= 2 step) and upload the STABLE pointer arrays: the batch
    /// scatter-write source pointers (per-row K-after-RoPE / V row buffer
    /// addresses -- model-lifetime stable) into `batch_src_{k,v}_ptrs_dev`.
    fn ensure_ragged_graph_state(&self) -> Option<()> {
        if self.ragged_graph_state.borrow().is_some() {
            return Some(());
        }
        let cfg = &self.config;
        let mb = self.max_batch_graph;
        // Stable scatter src pointer arrays: batch_k_rot[r] / batch_v_seqs[r]
        // device addresses (fixed for the model's lifetime).  NOTE
        // (batched-rope change): the ragged body no longer reads these --
        // it scatters from the per-m RopeBatchState k_z/v_batch rows -- but
        // the arrays remain model fields for the older equal-position
        // graph body's layout; the upload is kept harmless.
        let k_srcs: Vec<u64> = (0..mb)
            .map(|r| self.batch_k_rot[r].device_pointer().cu_deviceptr())
            .collect();
        let v_srcs: Vec<u64> = (0..mb)
            .map(|r| self.batch_v_seqs[r].device_pointer().cu_deviceptr())
            .collect();
        unsafe {
            let rc_k = cuda_core::sys::cuMemcpyHtoD_v2(
                self.batch_src_k_ptrs_dev,
                k_srcs.as_ptr() as *const std::ffi::c_void,
                (mb * 8) as usize,
            );
            let rc_v = cuda_core::sys::cuMemcpyHtoD_v2(
                self.batch_src_v_ptrs_dev,
                v_srcs.as_ptr() as *const std::ffi::c_void,
                (mb * 8) as usize,
            );
            if rc_k != 0 || rc_v != 0 {
                eprintln!("[m2p_graph] src ptr array upload failed (k={rc_k}, v={rc_v})");
                return None;
            }
        }
        *self.ragged_graph_state.borrow_mut() = Some(RaggedGraphState {
            hidden_stage: RefCell::new(vec![0.0; mb * self.h_pad]),
            kvlen_stage: RefCell::new(vec![0; mb]),
            kptr_stage: RefCell::new(vec![0; cfg.num_layers * mb]),
            vptr_stage: RefCell::new(vec![0; cfg.num_layers * mb]),
            logits: RefCell::new(std::collections::HashMap::new()),
        });
        Some(())
    }

    /// Allocate the per-m batched-rope state (see [`RopeBatchState`]).
    ///
    /// The q_z/k_z outputs start as sole-owner Arcs so the first
    /// `forward_rows_batch` call try_unwraps them (stable address per m
    /// for CUDA-graph capture; the reclaimed buffer is reused every call
    /// after that).
    fn new_rope_batch_state(&self, m: usize, stream: &Arc<Stream>) -> RopeBatchState {
        let cfg = &self.config;
        let half = cfg.head_dim / 2;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let f32_buf = |n: usize| {
            Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(stream)
                    .expect("rope batch: f32 buffer alloc"),
            )
        };
        RopeBatchState {
            d_positions: f32_buf(m),
            d_write_offs: Arc::new(
                api::zeros::<i32>(&[m])
                    .sync_on(stream)
                    .expect("rope batch: write offsets alloc"),
            ),
            cos_rows: f32_buf(m * half),
            sin_rows: f32_buf(m * half),
            q_z: Some(f32_buf(m * q_dim)),
            k_z: Some(f32_buf(m * kv_dim)),
            v_batch: f32_buf(m * kv_dim),
            k_src_ptrs: Arc::new(
                api::zeros::<u64>(&[m])
                    .sync_on(stream)
                    .expect("rope batch: k src ptrs alloc"),
            ),
            v_src_ptrs: Arc::new(
                api::zeros::<u64>(&[m])
                    .sync_on(stream)
                    .expect("rope batch: v src ptrs alloc"),
            ),
            pos_stage: vec![0.0; m],
            off_stage: vec![0; m],
            ksrc_stage: vec![0; m],
            vsrc_stage: vec![0; m],
        }
    }

    /// Per-step H->D refresh of the batched-rope device arrays: per-row
    /// positions (f32 bit-encoded), per-row KV write offsets (each
    /// session's kv_len), and the scatter source pointer arrays (k_z /
    /// v_batch row addresses).  Shared by the generic no-graph route and
    /// the ragged-graph per-step section; the cos/sin row GATHERS run
    /// separately (host-launched per step on the generic route, captured
    /// in-graph on the ragged route) so the graph replays re-gather at
    /// execution time.
    fn rope_batch_refresh(
        &self,
        rb: &mut RopeBatchState,
        m: usize,
        positions: &[u32],
        kv_caches: &[CutileKvCache],
    ) {
        let stream = self.matmul.stream();
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        rb.pos_stage.clear();
        rb.pos_stage
            .extend(positions.iter().take(m).map(|&p| f32::from_bits(p)));
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                rb.d_positions.device_pointer().cu_deviceptr(),
                rb.pos_stage.as_ptr(),
                m,
                stream,
            )
        }
        .expect("rope batch: positions H2D");
        rb.off_stage.clear();
        rb.off_stage
            .extend(kv_caches.iter().take(m).map(|kvc| kvc.seq_len() as i32));
        unsafe {
            cuda_core::memcpy_htod_async::<i32>(
                rb.d_write_offs.device_pointer().cu_deviceptr(),
                rb.off_stage.as_ptr(),
                m,
                stream,
            )
        }
        .expect("rope batch: write offsets H2D");
        let k_z_base = rb
            .k_z
            .as_ref()
            .expect("rope batch: k_z missing")
            .device_pointer()
            .cu_deviceptr();
        let v_base = rb.v_batch.device_pointer().cu_deviceptr();
        rb.ksrc_stage.clear();
        rb.vsrc_stage.clear();
        for r in 0..m {
            rb.ksrc_stage.push(k_z_base + (r * kv_dim * 4) as u64);
            rb.vsrc_stage.push(v_base + (r * kv_dim * 4) as u64);
        }
        unsafe {
            cuda_core::memcpy_htod_async::<u64>(
                rb.k_src_ptrs.device_pointer().cu_deviceptr(),
                rb.ksrc_stage.as_ptr(),
                m,
                stream,
            )
        }
        .expect("rope batch: k src ptrs H2D");
        unsafe {
            cuda_core::memcpy_htod_async::<u64>(
                rb.v_src_ptrs.device_pointer().cu_deviceptr(),
                rb.vsrc_stage.as_ptr(),
                m,
                stream,
            )
        }
        .expect("rope batch: v src ptrs H2D");
    }

    /// Launch the 2m per-row cos/sin table row gathers (each row's position
    /// read from `rb.d_positions` at EXECUTION time -- CUDA-graph stable).
    /// Runs per step on the generic route and in-graph on the ragged route.
    fn rope_batch_gather_rows(&self, rb: &RopeBatchState, m: usize) {
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();
        let (cos_t, sin_t, half, max_pos) = self
            .cutile_rope
            .table_ptrs()
            .expect("rope batch: table missing (route gates on it)");
        let pos_base = rb.d_positions.device_pointer().cu_deviceptr();
        let cos_base = rb.cos_rows.device_pointer().cu_deviceptr();
        let sin_base = rb.sin_rows.device_pointer().cu_deviceptr();
        for r in 0..m {
            self.kv_scatter_write
                .gather_row_by_device_pos(
                    cos_t,
                    cos_base + (r * half * 4) as u64,
                    pos_base + (r * 4) as u64,
                    half as u32,
                    max_pos as u32,
                    cu_stream,
                )
                .expect("rope batch: cos row gather failed");
            self.kv_scatter_write
                .gather_row_by_device_pos(
                    sin_t,
                    sin_base + (r * half * 4) as u64,
                    pos_base + (r * 4) as u64,
                    half as u32,
                    max_pos as u32,
                    cu_stream,
                )
                .expect("rope batch: sin row gather failed");
        }
    }

    /// The captured body of the ragged (position-synced) batch graph.
    ///
    /// Mirrors the generic no-graph m >= 2 path op-for-op -- the SAME
    /// kernels in the SAME order (per-(site,m) rmsnorm scratch, the
    /// gemm_any_d2d_batch m-loop batch GEMVs, the SAME batched per-row
    /// RoPE on the SAME ng.rope_batch buffers, the oxide batch attention,
    /// silu/add/pad helpers, the same ng.* per-m buffers) -- with every
    /// per-step value read from DEVICE memory at execution time:
    ///   (a) RoPE cos/sin rows are gathered per row from the per-m
    ///       d_positions array (the gathered rows feed the batched rope
    ///       kernel, which computes the identical rotation the generic
    ///       path's per-request table read does);
    ///   (b) the KV append runs through the per-row-offset batch scatter
    ///       twins (same in-kernel cast bit-math as the generic append's
    ///       cast + D2D -- probe-gated in bench-decode-ops);
    ///   (c) positions / write offsets / scatter src ptrs / kv_lens /
    ///       run base pointers are read from device arrays at execution
    ///       time.
    ///
    /// Runs unchanged OUTSIDE capture (warm-up: this step's real compute,
    /// which also populates every per-m pool the capture pass must not
    /// allocate in) and INSIDE capture (recorded, not executed).
    ///
    /// Returns the logits tensor (`gemm_out[(SLOT_LOGITS, vocab, m)]`).
    #[allow(clippy::too_many_arguments)]
    fn forward_batch_ragged_graph_body(
        &self,
        m: usize,
        dtype: crate::cutile_kv_cache::KvDtype,
    ) -> Arc<Tensor<f32>> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let inter = cfg.intermediate_size;
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();

        // In-graph per-row RoPE cos/sin gathers: each row's position is
        // read from the shared per-m d_positions array at EXECUTION time,
        // the gathered rows land in the [m * half] batch buffers the
        // batched rope kernel reads (the same buffers the generic route
        // uses -- op-for-op identity between the two routes).
        {
            let ng = self.nograph.borrow();
            let rb = ng
                .rope_batch
                .get(&m)
                .expect("ragged graph body: rope batch state missing");
            self.rope_batch_gather_rows(rb, m);
        }

        let kv_dim_u32 = kv_dim as u32;
        let kv_pad = next_pow2(kv_dim.div_ceil(BK) * BK);
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        #[allow(clippy::type_complexity)]
        let layer_names: Vec<(
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
        )> = (0..cfg.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                )
            })
            .collect();

        let mut hidden_dev: Arc<Tensor<f32>> = self.batch_hidden.clone();
        let mut hidden_side: usize = 0;

        for layer in 0..cfg.num_layers {
            let (
                ref input_ln_name,
                ref post_ln_name,
                ref q_w_name,
                ref k_w_name,
                ref v_w_name,
                ref o_w_name,
                ref gate_w_name,
                ref up_w_name,
                ref down_w_name,
            ) = layer_names[layer];

            // EAGLE taps (ragged graph body: same rows/op order as the
            // generic path; captured in-graph, pointers stable).
            self.eagle_tap_layer(0, layer, &hidden_dev, m, self.h_pad, false);
            self.eagle_tap_layer(1, layer, &hidden_dev, m, self.h_pad, false);
            self.eagle_tap_layer(2, layer, &hidden_dev, m, self.h_pad, false);

            // Pre-attention RMSNorm (same per-(site, m) scratch as the
            // generic path).
            let input_ln_w_dev = self
                .norm_weights
                .get(input_ln_name)
                .expect("input_layernorm weight missing");
            let normed_dev = {
                let mut ng = self.nograph.borrow_mut();
                let scratch = ng
                    .rms
                    .entry((0, m))
                    .or_insert_with(RmsnormScratch::empty);
                self.cutile_rmsnorm
                    .forward_device_fused_scratch(
                        stream,
                        hidden_dev.clone(),
                        input_ln_w_dev,
                        m,
                        h,
                        self.h_pad,
                        cfg.layer_norm_eps,
                        scratch,
                    )
                    .expect("ragged graph body: batch RMSNorm failed")
            };

            // QKV projections (m-loop batch GEMVs -- bit-identical per row).
            let q_dev = self.gemm_any_d2d_batch(&normed_dev, q_w_name, m, self.h_pad, SLOT_Q);
            let k_dev = self.gemm_any_d2d_batch(&normed_dev, k_w_name, m, self.h_pad, SLOT_K);
            let v_dev = self.gemm_any_d2d_batch(&normed_dev, v_w_name, m, self.h_pad, SLOT_V);
            drop(normed_dev);

            // Batched RoPE (ONE launch per tensor, the generic route's
            // kernel and buffers -- op-for-op identity): reads the strided
            // projection rows directly, rotates with the gathered per-row
            // table rows, writes the contiguous q_z / k_z outputs.
            let (q_rot_batch, k_src_dev, v_src_dev, offs_dev, v_base) = {
                let mut ng = self.nograph.borrow_mut();
                let rb = ng
                    .rope_batch
                    .get_mut(&m)
                    .expect("ragged graph body: rope batch state missing");
                let q_rot_batch = self
                    .cutile_rope
                    .forward_rows_batch(
                        &q_dev,
                        &rb.cos_rows,
                        &rb.sin_rows,
                        m,
                        n_heads,
                        head_dim,
                        self.q_pad,
                        &mut rb.q_z,
                        stream,
                    )
                    .expect("ragged graph body: batch Q RoPE failed");
                let _k_rot_batch = self
                    .cutile_rope
                    .forward_rows_batch(
                        &k_dev,
                        &rb.cos_rows,
                        &rb.sin_rows,
                        m,
                        n_kv_heads,
                        head_dim,
                        kv_pad,
                        &mut rb.k_z,
                        stream,
                    )
                    .expect("ragged graph body: batch K RoPE failed");
                (
                    q_rot_batch,
                    rb.k_src_ptrs.device_pointer().cu_deviceptr(),
                    rb.v_src_ptrs.device_pointer().cu_deviceptr(),
                    rb.d_write_offs.device_pointer().cu_deviceptr(),
                    rb.v_batch.device_pointer().cu_deviceptr(),
                )
            };
            // V extraction: m D->D rows into the contiguous v_batch staging
            // (the scatter source -- no per-request v buffers).
            for r in 0..m {
                unsafe {
                    cuda_core::memcpy_dtod_async::<f32>(
                        v_base + (r * kv_dim * 4) as u64,
                        v_dev.device_pointer().cu_deviceptr() + (r * kv_pad * 4) as u64,
                        kv_dim,
                        stream,
                    )
                }
                .expect("ragged graph body: v_batch D->D");
            }

            // KV scatter-write: ONE batch launch per tensor, every row's
            // src ptr / cache base / write offset read from device arrays
            // at execution time (composition-independent replay).
            {
                let bases_k = self.batch_attn_all_k_ptrs + (layer * m * 8) as u64;
                let bases_v = self.batch_attn_all_v_ptrs + (layer * m * 8) as u64;
                let res = match dtype {
                    crate::cutile_kv_cache::KvDtype::F32 => self
                        .kv_scatter_write
                        .copy_m_with_per_row_offsets(
                            k_src_dev,
                            bases_k,
                            offs_dev,
                            kv_dim_u32,
                            m as u32,
                            cu_stream,
                        )
                        .and_then(|_| {
                            self.kv_scatter_write.copy_m_with_per_row_offsets(
                                v_src_dev,
                                bases_v,
                                offs_dev,
                                kv_dim_u32,
                                m as u32,
                                cu_stream,
                            )
                        }),
                    crate::cutile_kv_cache::KvDtype::F16 => self
                        .kv_scatter_write
                        .copy_m_with_per_row_offsets_f16(
                            k_src_dev,
                            bases_k,
                            offs_dev,
                            kv_dim_u32,
                            m as u32,
                            cu_stream,
                        )
                        .and_then(|_| {
                            self.kv_scatter_write.copy_m_with_per_row_offsets_f16(
                                v_src_dev,
                                bases_v,
                                offs_dev,
                                kv_dim_u32,
                                m as u32,
                                cu_stream,
                            )
                        }),
                    crate::cutile_kv_cache::KvDtype::E4M3 => self
                        .kv_scatter_write
                        .copy_m_with_per_row_offsets_e4m3(
                            k_src_dev,
                            bases_k,
                            offs_dev,
                            kv_dim_u32,
                            m as u32,
                            cu_stream,
                        )
                        .and_then(|_| {
                            self.kv_scatter_write.copy_m_with_per_row_offsets_e4m3(
                                v_src_dev,
                                bases_v,
                                offs_dev,
                                kv_dim_u32,
                                m as u32,
                                cu_stream,
                            )
                        }),
                };
                res.expect("ragged graph body: KV scatter-write failed");
            }

            // Batch flash attention: the oxide batch kernel on per-layer
            // device ptr arrays + per-row kv_lens (all refreshed per step).
            // The batched rope's q_z output IS the attention Q input -- no
            // q_batch concat copies.
            let attn_out_dev = {
                let oda = self.oxide_decode_attn.as_ref().unwrap();
                let attn_out = {
                    let mut ng = self.nograph.borrow_mut();
                    ng.attn_out
                        .entry(m)
                        .or_insert_with(|| {
                            Arc::new(
                                cutile::api::zeros::<f32>(&[m * q_dim])
                                    .sync_on(stream)
                                    .expect("ragged graph body: batch attn out alloc"),
                            )
                        })
                        .clone()
                };
                let layer_k_ptrs_dev = self.batch_attn_all_k_ptrs + (layer * m * 8) as u64;
                let layer_v_ptrs_dev = self.batch_attn_all_v_ptrs + (layer * m * 8) as u64;
                let res = match dtype {
                    crate::cutile_kv_cache::KvDtype::F16 => oda.forward_batch_d2d_ptrs_f16(
                        &attn_out,
                        &q_rot_batch,
                        layer_k_ptrs_dev,
                        layer_v_ptrs_dev,
                        self.batch_attn_kv_lens_dev,
                        m,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                    ),
                    crate::cutile_kv_cache::KvDtype::E4M3 => oda.forward_batch_d2d_ptrs_e4m3(
                        &attn_out,
                        &q_rot_batch,
                        layer_k_ptrs_dev,
                        layer_v_ptrs_dev,
                        self.batch_attn_kv_lens_dev,
                        m,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                    ),
                    crate::cutile_kv_cache::KvDtype::F32 => oda.forward_batch_d2d_ptrs(
                        &attn_out,
                        &q_rot_batch,
                        layer_k_ptrs_dev,
                        layer_v_ptrs_dev,
                        self.batch_attn_kv_lens_dev,
                        m,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                    ),
                };
                res.expect("ragged graph body: oxide_decode_attn_batch failed");
                attn_out
            };

            // O-projection (generic-path structure).
            let attn_padded = self.attn_out_to_oproj_device_m(&attn_out_dev, q_dim, self.q_pad, m);
            let o_dev = self.gemm_any_d2d_batch(&attn_padded, o_w_name, m, self.q_pad, SLOT_O);
            let o_padded = self.pad_rows_device(&o_dev, h, self.h_pad, m, &self.oproj_pad_scratch);
            hidden_dev = {
                let mut ng = self.nograph.borrow_mut();
                let scr = &mut ng.hidden.entry(m).or_insert([None, None])[hidden_side ^ 1];
                self.add_device_scratch(&hidden_dev, &o_padded, m * self.h_pad, scr)
            };
            hidden_side ^= 1;

            // Post-attention RMSNorm.
            let post_ln_w_dev = self
                .norm_weights
                .get(post_ln_name)
                .expect("post_attention_layernorm weight missing");
            let normed2_dev = {
                let mut ng = self.nograph.borrow_mut();
                let scratch = ng
                    .rms
                    .entry((1, m))
                    .or_insert_with(RmsnormScratch::empty);
                self.cutile_rmsnorm
                    .forward_device_fused_scratch(
                        stream,
                        hidden_dev.clone(),
                        post_ln_w_dev,
                        m,
                        h,
                        self.h_pad,
                        cfg.layer_norm_eps,
                        scratch,
                    )
                    .expect("ragged graph body: batch post-attn RMSNorm failed")
            };

            // FFN gate/up projections.
            let gate_dev =
                self.gemm_any_d2d_batch(&normed2_dev, gate_w_name, m, self.h_pad, SLOT_GATE);
            let up_dev = self.gemm_any_d2d_batch(&normed2_dev, up_w_name, m, self.h_pad, SLOT_UP);
            drop(normed2_dev);

            // Gated multiply (same per-m scratch as the generic path).
            let gs_dev = if cfg.hidden_act == crate::config::HiddenAct::GeGLU {
                let mut ng = self.nograph.borrow_mut();
                let scr = ng.silu.entry(m).or_insert(None);
                self.cutile_elementwise
                    .gelu_mul_device_scratch(
                        &gate_dev,
                        &up_dev,
                        m,
                        cfg.intermediate_size,
                        scr,
                        &stream,
                    )
                    .expect("ragged graph body: batch gelu_mul_device failed")
            } else {
                let mut ng = self.nograph.borrow_mut();
                let scr = ng.silu.entry(m).or_insert(None);
                self.cutile_elementwise
                    .silu_mul_device_scratch(
                        &gate_dev,
                        &up_dev,
                        m,
                        cfg.intermediate_size,
                        scr,
                        &stream,
                    )
                    .expect("ragged graph body: batch silu_mul_device failed")
            };
            // inter -> inter_pad (same per-m buffer + row D->D copies).
            let inter_sz = cfg.intermediate_size;
            let gs_padded = if self.inter_pad == inter_sz {
                gs_dev
            } else {
                let padded = {
                    let mut ng = self.nograph.borrow_mut();
                    ng.inter_pad
                        .entry(m)
                        .or_insert_with(|| {
                            Arc::new(
                                api::zeros::<f32>(&[m * self.inter_pad])
                                    .sync_on(stream)
                                    .expect("ragged graph body: gs inter pad alloc"),
                            )
                        })
                        .clone()
                };
                let src_base = gs_dev.device_pointer().cu_deviceptr();
                let dst_base = padded.device_pointer().cu_deviceptr();
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            dst_base + (r * self.inter_pad * 4) as u64,
                            src_base + (r * inter_sz * 4) as u64,
                            inter_sz,
                            stream,
                        )
                        .expect("ragged graph body: gs inter pad D->D");
                    }
                }
                drop(gs_dev);
                padded
            };
            let down_dev =
                self.gemm_any_d2d_batch(&gs_padded, down_w_name, m, self.inter_pad, SLOT_DOWN);

            let down_padded =
                self.pad_rows_device(&down_dev, h, self.h_pad, m, &self.down_pad_scratch);
            hidden_dev = {
                let mut ng = self.nograph.borrow_mut();
                let scr = &mut ng.hidden.entry(m).or_insert([None, None])[hidden_side ^ 1];
                self.add_device_scratch(&hidden_dev, &down_padded, m * self.h_pad, scr)
            };
            hidden_side ^= 1;
        }

        // Final norm + lm_head INSIDE the graph (the m=1 route's shape):
        // the logits land in gemm_out[(SLOT_LOGITS, vocab, m)] -- the same
        // buffer the generic path's lm_head batch GEMV writes.
        let final_ln_w_dev = self
            .norm_weights
            .get("model.norm.weight")
            .expect("model.norm weight missing");
        let last_dev = {
            let mut ng = self.nograph.borrow_mut();
            let scratch = ng
                .rms
                .entry((2, m))
                .or_insert_with(RmsnormScratch::empty);
            self.cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    hidden_dev,
                    final_ln_w_dev,
                    m,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                    scratch,
                )
                .expect("ragged graph body: batch final RMSNorm failed")
        };
        self.gemm_any_d2d_batch(&last_dev, "lm_head.weight", m, self.h_pad, SLOT_LOGITS)
    }

    /// m >= 2 ragged (position-synced) batch decode through a CUDA graph.
    ///
    /// Per step (outside the graph): upload the embeddings, per-row
    /// positions, per-row write offsets, per-row kv_lens, and the
    /// per-layer K/V run base pointers into the stable device arrays, then
    /// replay the (m, dtype)-keyed graph.  On the first step for a key the
    /// body runs once for real (this step's compute + warm-up of every
    /// per-m pool -- allocation inside capture is DriverError 900), is
    /// synced, and is then captured (recorded, not executed).
    ///
    /// Returns None only when the state cannot be initialized; capture
    /// failures fall back to the (already computed) warm-up result and
    /// simply don't cache a graph.
    fn forward_batch_ragged_graph(
        &self,
        hidden: &[f32],
        positions: &[u32],
        kv_caches: &mut [CutileKvCache],
        greedy: &[bool],
    ) -> Option<Vec<crate::model::BatchDecodeOutput>> {
        let m = kv_caches.len();
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let stream = self.matmul.stream();
        let cu_stream = stream.cu_stream();
        let dtype = kv_caches[0].kv_dtype();
        let dtype_tag = match dtype {
            crate::cutile_kv_cache::KvDtype::F32 => 0u8,
            crate::cutile_kv_cache::KvDtype::F16 => 1u8,
            crate::cutile_kv_cache::KvDtype::E4M3 => 2u8,
        };

        self.ensure_ragged_graph_state()?;
        let rs_ref = self.ragged_graph_state.borrow();
        let rs = rs_ref.as_ref().unwrap();

        // -- Per-step uploads (stable host staging; stream-ordered) -------
        // Embeddings -> batch_hidden rows (h -> h_pad padded, interleaved:
        // row r's valid h elements followed by its zero pad tail).
        {
            let mut stage = rs.hidden_stage.borrow_mut();
            stage.clear();
            if self.h_pad == h {
                stage.extend_from_slice(hidden);
            } else {
                let pad = vec![0.0f32; self.h_pad - h];
                for r in 0..m {
                    stage.extend_from_slice(&hidden[r * h..(r + 1) * h]);
                    stage.extend_from_slice(&pad);
                }
            }
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    self.batch_hidden.device_pointer().cu_deviceptr(),
                    stage.as_ptr(),
                    m * self.h_pad,
                    stream,
                )
            }
            .expect("m2p graph: batch_hidden H->D");
        }
        // Per-row positions + KV write offsets + scatter src pointers for
        // the batched-rope arrays (the SAME per-m RopeBatchState the
        // generic route uses; the cos/sin row gathers run IN-graph).
        {
            let mut ng = self.nograph.borrow_mut();
            let rb = ng
                .rope_batch
                .entry(m)
                .or_insert_with(|| self.new_rope_batch_state(m, stream));
            self.rope_batch_refresh(rb, m, positions, kv_caches);
        }
        // Per-row kv_lens (+1).
        {
            let mut kl = rs.kvlen_stage.borrow_mut();
            kl.clear();
            kl.extend(kv_caches.iter().map(|kvc| (kvc.seq_len() + 1) as i32));
            unsafe {
                cuda_core::sys::cuMemcpyHtoDAsync_v2(
                    self.batch_attn_kv_lens_dev,
                    kl.as_ptr() as *const std::ffi::c_void,
                    m * 4,
                    cu_stream,
                );
            }
        }
        // Per-layer K/V run base pointers: one [layers][m] upload whose row
        // stride m matches the graphs' baked layer*m*8 offsets.
        {
            let mut kp = rs.kptr_stage.borrow_mut();
            let mut vp = rs.vptr_stage.borrow_mut();
            kp.clear();
            vp.clear();
            for l in 0..cfg.num_layers {
                for kvc in kv_caches.iter().take(m) {
                    let (k, v) = kvc.kv_device_base_ptrs(l);
                    kp.push(k);
                    vp.push(v);
                }
            }
            debug_assert_eq!(kp.len(), cfg.num_layers * m);
            unsafe {
                cuda_core::sys::cuMemcpyHtoDAsync_v2(
                    self.batch_attn_all_k_ptrs,
                    kp.as_ptr() as *const std::ffi::c_void,
                    cfg.num_layers * m * 8,
                    cu_stream,
                );
                cuda_core::sys::cuMemcpyHtoDAsync_v2(
                    self.batch_attn_all_v_ptrs,
                    vp.as_ptr() as *const std::ffi::c_void,
                    cfg.num_layers * m * 8,
                    cu_stream,
                );
            }
        }

        // -- Replay or capture ----------------------------------------------
        let mut graphs = self.ragged_batch_graphs.borrow_mut();
        if let Some(dg) = graphs.get(&(m, dtype_tag)) {
            unsafe {
                cuda_core::sys::cuGraphLaunch(dg.cu_exec, cu_stream);
            }
            unsafe {
                stream.synchronize().expect("m2p graph replay sync");
            }
            drop(graphs);
            drop(rs_ref);
            for kvc in kv_caches.iter_mut().take(m) {
                kvc.advance_host_seq_len(1);
                kvc.mark_host_stale();
            }
            let logits_dev = self
                .ragged_graph_state
                .borrow()
                .as_ref()
                .unwrap()
                .logits
                .borrow()
                .get(&(m, dtype_tag))
                .cloned()
                .expect("m2p graph: logits buffer missing after replay");
            return Some(self.finish_batch_outputs(&logits_dev, m, greedy));
        }

        // Warm-up: run the body for real (this step's compute; also
        // populates every per-m pool so the capture pass allocates
        // nothing -- allocation inside capture is DriverError 900), then
        // capture the same op sequence (recorded, NOT executed).
        let warm_logits = self.forward_batch_ragged_graph_body(m, dtype);
        self.quiesce_retirement_before_capture(&stream);
        self.ensure_attn_pad_buf(m);
        self.ensure_residual_pad_bufs(m);
        let relaxed = cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
        if unsafe { stream.begin_capture(relaxed) }.is_err() {
            eprintln!("[m2p_graph] begin_capture failed (m={m}); warm-up result used");
        } else {
            let cap_logits = self.forward_batch_ragged_graph_body(m, dtype);
            match unsafe { stream.end_capture() } {
                Ok(cu_graph) => {
                    let mut cu_exec_uninit =
                        std::mem::MaybeUninit::<cuda_core::sys::CUgraphExec>::uninit();
                    let rc = unsafe {
                        cuda_core::sys::cuGraphInstantiateWithFlags(
                            cu_exec_uninit.as_mut_ptr(),
                            cu_graph,
                            0,
                        )
                    };
                    if rc != 0 {
                        eprintln!("[m2p_graph] instantiate rc={rc} (m={m}); warm-up result used");
                    } else {
                        let cu_exec = unsafe { cu_exec_uninit.assume_init() };
                        let rc_up = unsafe { cuda_core::sys::cuGraphUpload(cu_exec, cu_stream) };
                        if rc_up != 0 {
                            eprintln!(
                                "[m2p_graph] cuGraphUpload rc={rc_up} (continuing; first launch uploads)"
                            );
                        }
                        eprintln!(
                            "[m2p_graph] captured m={m} dtype={dtype_tag} ({} layers)",
                            cfg.num_layers
                        );
                        rs.logits
                            .borrow_mut()
                            .insert((m, dtype_tag), cap_logits.clone());
                        graphs.insert(
                            (m, dtype_tag),
                            BatchDecodeGraph {
                                cu_exec,
                                cu_graph,
                                device: Arc::new(stream.context().device()),
                                m,
                                // Unused: this route validates nothing --
                                // every per-step value is device-read, so
                                // there is nothing to go stale.
                                captured_k_ptrs: vec![],
                                captured_v_ptrs: vec![],
                                captured_capacity_gens: vec![],
                            },
                        );
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[m2p_graph] end_capture failed: {e:?} (m={m}); warm-up result used"
                    );
                }
            }
        }
        drop(graphs);
        drop(rs_ref);
        // The capture pass recorded but did not execute; the warm-up run's
        // logits (same buffer) are this step's result either way.
        for kvc in kv_caches.iter_mut().take(m) {
            kvc.advance_host_seq_len(1);
            kvc.mark_host_stale();
        }
        Some(self.finish_batch_outputs(&warm_logits, m, greedy))
    }

    /// Greedy argmax / logits download tail shared by the generic and
    /// ragged-graph batch paths (extracted verbatim from the generic tail
    /// -- the same kernels, the same semantics).
    fn finish_batch_outputs(
        &self,
        logits_dev: &Arc<Tensor<f32>>,
        m: usize,
        greedy: &[bool],
    ) -> Vec<crate::model::BatchDecodeOutput> {
        let vocab = self.config.vocab_size;
        let stream = self.matmul.stream();
        let any_greedy = greedy.iter().any(|&g| g);
        let all_greedy = greedy.iter().all(|&g| g);
        if any_greedy && self.greedy_argmax.is_some() {
            let ga = self.greedy_argmax.as_ref().unwrap();
            let argmax_out = {
                let mut ng = self.nograph.borrow_mut();
                ng.argmax_out
                    .entry(m)
                    .or_insert_with(|| {
                        Arc::new(
                            cutile::api::zeros::<u32>(&[2 * m])
                                .sync_on(stream)
                                .expect("batch argmax out alloc"),
                        )
                    })
                    .clone()
            };
            // Zero the packed (key<<32|idx) slots: any real non-NaN float
            // packs to a nonzero key, so a zeroed slot cannot win.
            unsafe {
                cuda_core::sys::cuMemsetD32Async(
                    argmax_out.device_pointer().cu_deviceptr(),
                    0,
                    2 * m as usize,
                    stream.cu_stream(),
                );
            }
            let logits_base = logits_dev.device_pointer().cu_deviceptr();
            let out_base = argmax_out.device_pointer().cu_deviceptr();
            for (r, &g) in greedy.iter().enumerate() {
                if g {
                    ga.launch_ptr(
                        logits_base + (r * vocab * 4) as u64,
                        out_base + (r * 8) as u64,
                        vocab,
                    )
                    .expect("batch greedy argmax launch");
                }
            }
            let tokens = argmax_out
                .to_host_vec()
                .sync_on(stream)
                .expect("batch argmax download");
            if all_greedy {
                return (0..m)
                    .map(|r| crate::model::BatchDecodeOutput::Token(tokens[2 * r]))
                    .collect();
            }
            // Mixed batch: download the logits for the sampling rows, then
            // resolve the greedy rows from the already-computed argmax.
            let logits_flat = self.download_logits(&logits_dev);
            return (0..m)
                .map(|r| {
                    if greedy[r] {
                        crate::model::BatchDecodeOutput::Token(tokens[2 * r])
                    } else {
                        crate::model::BatchDecodeOutput::Logits(
                            logits_flat[r * vocab..(r + 1) * vocab].to_vec(),
                        )
                    }
                })
                .collect();
        }

        let logits_flat = self.download_logits(&logits_dev);
        let rows: Vec<Vec<f32>> = logits_flat.chunks(vocab).take(m).map(|c| c.to_vec()).collect();
        assert_eq!(
            rows.len(),
            m,
            "forward_batch_decode (m2p graph): {} logit rows for m={} (logits_flat len {})",
            rows.len(),
            m,
            logits_flat.len()
        );
        rows.into_iter()
            .zip(greedy.iter())
            .map(|(logits, &g)| {
                if g {
                    crate::model::BatchDecodeOutput::Token(crate::model::greedy_argmax_host(&logits))
                } else {
                    crate::model::BatchDecodeOutput::Logits(logits)
                }
            })
            .collect()
    }

    /// Batched decode: M requests x 1 token each, processed in a single GPU pass.
    ///
    /// Each request has its own KV cache (`kv_caches[r]`) and current token
    /// (`token_ids[r]`) at position `positions[r]`. Returns M logit vectors
    /// (one per request, length = vocab_size).
    ///
    /// Uses `oxide_decode_attn_batch` for flash attention -- grid = M x n_heads
    /// blocks fills all 170 RTX-5090 SMs for batch >= 5.
    pub fn forward_batch_decode(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        qweights: &QuantizedWeights,
        kv_caches: &mut [CutileKvCache],
    ) -> Vec<Vec<f32>> {
        assert!(
            !self.is_hybrid,
            "hybrid models: batch decode is v1-unsupported (host-bridged attention/GDN, \
             single-session forward_hybrid only)"
        );
        let out = self.forward_batch_decode_greedy(
            token_ids,
            positions,
            qweights,
            kv_caches,
            &vec![false; token_ids.len()],
        );
        out.into_iter()
            .map(|o| match o {
                crate::model::BatchDecodeOutput::Logits(v) => v,
                crate::model::BatchDecodeOutput::Token(_) => {
                    unreachable!("forward_batch_decode: greedy token with greedy=[]")
                }
            })
            .collect()
    }

    /// Dtype-aware batch decode: rows flagged `greedy` are reduced to their
    /// sampled token via the GPU greedy-argmax kernel BEFORE the logits
    /// download (4 bytes instead of a vocab-sized row); sampling rows keep
    /// full logits.  All-greedy batches (the serving default: temperature 0,
    /// no penalties) skip the logits download entirely.
    pub fn forward_batch_decode_greedy(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        qweights: &QuantizedWeights,
        kv_caches: &mut [CutileKvCache],
        greedy: &[bool],
    ) -> Vec<crate::model::BatchDecodeOutput> {
        assert!(
            !self.is_hybrid,
            "hybrid models: batch decode is v1-unsupported (host-bridged attention/GDN, \
             single-session forward_hybrid only)"
        );
        assert_eq!(token_ids.len(), kv_caches.len());
        assert_eq!(positions.len(), kv_caches.len());
        assert_eq!(greedy.len(), token_ids.len());
        let m = token_ids.len();
        if m == 0 {
            return vec![];
        }

        // Gemma-4 / MLA v1: no batch fast paths (graphs, ragged batches)
        // -- run each row through the single-sequence forward.
        // Composition-invariant by construction (every row takes the same
        // path regardless of m); correctness-first, perf follow-up.
        if self.config.gemma4.is_some() || self.config.mla.is_some() {
            return (0..m)
                .map(|r| {
                    let logits =
                        self.forward(positions[r] as usize, &[token_ids[r]], qweights, &mut kv_caches[r]);
                    kv_caches[r].advance(1);
                    if greedy[r] {
                        let arg = logits
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                            .map(|(i, _)| i as u32)
                            .unwrap_or(0);
                        crate::model::BatchDecodeOutput::Token(arg)
                    } else {
                        crate::model::BatchDecodeOutput::Logits(logits)
                    }
                })
                .collect();
        }

        // NOTE: no m==1 special case.  Routing a lone sequence through
        // the single-seq graph path (exact kpar kernels) while multi-seq
        // steps run the generic path makes a session's logits depend on
        // batch COMPOSITION -- the p24 streaming A/B requires
        // composition-invariant output (byte-identical runs with and
        // without pool pressure).  The generic path computes every
        // request independently (per-row GEMVs, per-request attention),
        // so m=1 through it matches any m.

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let vocab = cfg.vocab_size;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let stream = self.matmul.stream();

        // Pooled caches (p20 4b-3): grow every run to hold the next token
        // BEFORE the graph replays (the scatter-write destinations and the
        // attention pointers are baked at capture time).  Extend-in-place
        // keeps the pointers stable; a realloc triggers re-capture via the
        // pointer validation below.  No-op when the run has headroom.
        for r in 0..m {
            kv_caches[r]
                .ensure_capacity(kv_caches[r].seq_len() + 1)
                .expect("batch KV run growth failed (pool exhausted?)");
        }

        // -- 1. Embedding lookup (CPU) ------------------------------------------
        let embed = qweights
            .get_f32("model.embed_tokens.weight")
            .expect("embed_tokens.weight not found");
        let mut hidden = vec![0.0f32; m * h];
        for (r, &tok) in token_ids.iter().enumerate() {
            hidden[r * h..(r + 1) * h]
                .copy_from_slice(&embed[tok as usize * h..(tok as usize + 1) * h]);
        }
        if cfg.embedding_scale {
            let s = (h as f32).sqrt();
            for v in &mut hidden {
                *v *= s;
            }
        }

        // -- m=1 single-seq CUDA-graph route ------------------------------------
        // The one allowed m-dependent DISPATCH: the captured composition is
        // pinned to the generic path's per-op kernels (per-row kpar GEMVs
        // via gemm_any_d2d_slot -- the same function the m=1 arm of
        // gemm_any_d2d_batch dispatches; the kper attention twins the
        // per-request fallback dispatches; the dtype scatter-write twins
        // applying the same cast bit-math as d2d_into_pool; RoPE via the
        // same from_table kernel the generic path's seq_len==1 fast path
        // uses), so a session decoded ALONE through the graph produces
        // BIT-IDENTICAL logits to the same session decoded inside a batch
        // -- the composition-invariance gates (6-client kv-swap A/B,
        // bench-ab-repro) prove it.  The graph eliminates ~200
        // cuLaunchKernel submissions per step (the generic m=1 step is
        // launch-latency-bound at ~9-10 ms vs the graph's ~4.6 ms).
        // TEMPURA_NO_M1_GRAPH=1 bisects back to the generic path.
        if m == 1
            && std::env::var("TEMPURA_NO_M1_GRAPH").as_deref() != Ok("1")
            && self.oxide_decode_attn.is_some()
            && kv_caches[0].has_device_kv()
            && !cfg.use_alibi
            && positions[0] >= 1
            && (positions[0] as usize) < self.cutile_rope.table_max_pos()
        {
            if let Some(logits_dev) =
                self.forward_decode_with_graph_pooled(&hidden[..h], positions[0], &mut kv_caches[0])
            {
                // Same post-step contract as the generic path below.
                kv_caches[0].advance_host_seq_len(1);
                kv_caches[0].mark_host_stale();
                if greedy[0] && self.greedy_argmax.is_some() {
                    let ga = self.greedy_argmax.as_ref().unwrap();
                    let argmax_out = {
                        let mut ng = self.nograph.borrow_mut();
                        ng.argmax_out
                            .entry(1usize)
                            .or_insert_with(|| {
                                Arc::new(
                                    cutile::api::zeros::<u32>(&[2])
                                        .sync_on(stream)
                                        .expect("m=1 argmax out alloc"),
                                )
                            })
                            .clone()
                    };
                    unsafe {
                        cuda_core::sys::cuMemsetD32Async(
                            argmax_out.device_pointer().cu_deviceptr(),
                            0,
                            2,
                            stream.cu_stream(),
                        );
                    }
                    ga.launch_ptr(
                        logits_dev.device_pointer().cu_deviceptr(),
                        argmax_out.device_pointer().cu_deviceptr(),
                        vocab,
                    )
                    .expect("m=1 graph greedy argmax launch");
                    let tokens = argmax_out
                        .to_host_vec()
                        .sync_on(stream)
                        .expect("m=1 argmax download");
                    return vec![crate::model::BatchDecodeOutput::Token(tokens[0])];
                }
                let mut logits = self.download_logits(&logits_dev);
                // The slot/kpar output may be oversized (max(inter, vocab));
                // the generic path returns exactly [vocab].
                logits.truncate(vocab);
                return vec![crate::model::BatchDecodeOutput::Logits(logits)];
            }
            // None: capture failed -- fall through to the generic path.
        }

        // -- Batched per-row RoPE route gate ------------------------------------
        // Both the m>=2 ragged graph body AND the generic no-graph path
        // route their Q/K rotation through the ONE-launch batched rope
        // (cutile_rope_rows_batch) when these hold; otherwise both fall
        // back to the per-request chain (bit-identical outputs either
        // way -- the batched kernel is the same table rotation, probe-
        // gated in bench-decode-ops "batched rope rows").  The conditions
        // are model-constant except the per-step position range, so the
        // two paths stay op-for-op identical.
        // TEMPURA_NO_BATCH_ROPE=1 bisects back to the per-request chain.
        let rope_batch_ok = {
            let half = head_dim / 2;
            let kv_pad = next_pow2(kv_dim.div_ceil(BK) * BK);
            let dtype = kv_caches[0].kv_dtype();
            m >= 2
                && std::env::var("TEMPURA_NO_BATCH_ROPE").as_deref() != Ok("1")
                && !self.debug_nan_trace
                && !cfg.use_alibi
                && self.oxide_decode_attn.is_some()
                && kv_caches.iter().all(|kvc| kvc.has_device_kv())
                && kv_caches.iter().all(|kvc| kvc.kv_dtype() == dtype)
                && positions.iter().all(|&p| {
                    p >= 1 && (p as usize) < self.cutile_rope.table_max_pos()
                })
                && tempura_kernels::cutile_rope::CutileRoPE::tile_geometry(head_dim).is_none()
                && self.q_pad % half == 0
                && kv_pad % half == 0
                && match dtype {
                    crate::cutile_kv_cache::KvDtype::F16 => self
                        .oxide_decode_attn
                        .as_ref()
                        .map(|o| o.has_batch_f16())
                        .unwrap_or(false),
                    crate::cutile_kv_cache::KvDtype::E4M3 => self
                        .oxide_decode_attn
                        .as_ref()
                        .map(|o| o.has_batch_e4m3())
                        .unwrap_or(false),
                    crate::cutile_kv_cache::KvDtype::F32 => self
                        .oxide_decode_attn
                        .as_ref()
                        .map(|o| o.has_batch())
                        .unwrap_or(false),
                }
        };

        // -- m>=2 ragged position-synced batch graph (f16/e4m3 pools) ----------
        // The serving route: every per-step scalar (per-row positions, KV
        // write offsets, kv_lens, per-layer run base pointers) is device-
        // read, so the (m, dtype)-keyed graphs are batch-COMPOSITION-
        // independent -- ragged positions and session churn are fine (that
        // is the point).  The captured composition is pinned to the
        // generic no-graph path's per-op kernels (the same gemm_any_d2d_
        // batch m-loop GEMVs, the same per-(site,m) rmsnorm scratch, the
        // same batched per-row RoPE, the oxide batch attention, scatter
        // twins with the generic append's cast bit-math), so graph-routed
        // and generic-routed steps are bit-identical and the m-dependent
        // ROUTING is safe (the m=1 precedent).  f32 pools keep the
        // existing paths (the equal-position graph reads the shared
        // batch_attn_* arrays with capture-time values).  TEMPURA_NO_
        // M2P_GRAPH=1 bisects back to the generic path.
        if m >= 2
            && m <= self.max_batch_graph
            && std::env::var("TEMPURA_NO_M2P_GRAPH").as_deref() != Ok("1")
            && rope_batch_ok
            && kv_caches[0].kv_dtype() != crate::cutile_kv_cache::KvDtype::F32
            && !self.debug_nan_trace
            && self.oxide_decode_attn.is_some()
            && kv_caches.iter().all(|kvc| kvc.has_device_kv())
            && !cfg.use_alibi
            && positions.iter().all(|&p| {
                p >= 1 && (p as usize) < self.cutile_rope.table_max_pos()
            })
        {
            let dtype = kv_caches[0].kv_dtype();
            let dtype_uniform = kv_caches.iter().all(|kvc| kvc.kv_dtype() == dtype);
            let oda = self.oxide_decode_attn.as_ref().unwrap();
            let twin_ok = match dtype {
                crate::cutile_kv_cache::KvDtype::F16 => oda.has_batch_f16(),
                crate::cutile_kv_cache::KvDtype::E4M3 => oda.has_batch_e4m3(),
                crate::cutile_kv_cache::KvDtype::F32 => false,
            };
            if dtype_uniform && twin_ok {
                if let Some(out) =
                    self.forward_batch_ragged_graph(&hidden, positions, kv_caches, greedy)
                {
                    return out;
                }
                // None: state init failed -- fall through to the generic path.
            }
        }

        // -- Batch CUDA graph path ---------------------------------------------
        // Use the pre-captured CUDA graph when:
        //   (a) All KV caches have device-resident KV (GPU flash attention).
        //   (b) All Q4K sm120 batch kernel is available.
        //   (c) M <= max_batch_graph.
        //   (d) !use_alibi.
        //   (e) All positions are equal (synchronised batch decode).
        //   (f) oxide_decode_attn present -- the captured attention must read
        //       kv_len from device memory; the cuTile flash-attn fallback takes
        //       kv_len as a host launch scalar the graph would bake and replay
        //       stale.
        //   (g) position < RoPE table_max_pos -- the captured RoPE gathers the
        //       cos/sin row by device-side position; beyond the table the
        //       gather would clamp to the last row (wrong rotation).
        // Batch graph only for M >= 2 (M=1 uses the single-seq graph via forward()).
        // All M sequences must have the same position (synchronised batch decode).
        // All projection weights must be Q4K (checked once at model load time).
        let positions_equal = positions.windows(2).all(|w| w[0] == w[1]);
        let kv_all_device = kv_caches.iter().all(|kvc| kvc.has_device_kv());
        // f16/e4m3 pools cannot use the captured batch graphs yet
        // (kv_scatter_write and the graph-baked attention are f32) -- the
        // ragged no-graph path handles them (serving is ragged anyway).
        let kv_all_f32 = kv_caches.iter().all(|kvc| kvc.kv_f32());
        let base_ok = m >= 2
            && m <= self.max_batch_graph
            && kv_all_device
            && kv_all_f32
            && !cfg.use_alibi
            && positions_equal
            && self.oxide_decode_attn.is_some()
            && (positions[0] as usize) < self.cutile_rope.table_max_pos();
        // Q4K dp4a/sm120 batch graph: requires oxide Q4K batch kernel.
        let can_q4k_graph = base_ok
            && self.all_proj_q4k
            && self
                .oxide_q4k_gemv
                .as_ref()
                .map(|o| o.has_streamk_batch() || o.has_mma_batch() || o.has_sm120_batch())
                .unwrap_or(false);
        // MXFP4 tensor-core batch graph: Q/K/O/gate/up in MXFP4 tiled; no Q4K batch kernel needed.
        let can_mxfp4_graph = base_ok && self.mxfp4_eligible_for_batch_graph();
        let can_graph = can_q4k_graph || can_mxfp4_graph;

        if can_graph {
            let embeddings: Vec<Vec<f32>> = (0..m)
                .map(|r| hidden[r * h..(r + 1) * h].to_vec())
                .collect();
            let results =
                self.forward_batch_decode_with_graph(&embeddings, positions, qweights, kv_caches);
            if !results.is_empty() {
                // Graph path: logits are already downloaded; greedy rows
                // reduce to a host argmax (same semantics as the GPU
                // kernel).  The serving pool is f16/e4m3 and always takes
                // the no-graph tail below -- this branch serves the f32
                // synchronized-position batch path.
                return results
                    .into_iter()
                    .zip(greedy.iter())
                    .map(|(logits, &g)| {
                        if g {
                            crate::model::BatchDecodeOutput::Token(
                                crate::model::greedy_argmax_host(&logits),
                            )
                        } else {
                            crate::model::BatchDecodeOutput::Logits(logits)
                        }
                    })
                    .collect();
            }
            // Empty result means graph update failed -- fall through to no-graph path.
        }

        let layer_names: Vec<_> = (0..cfg.num_layers)
            .map(|l| {
                let p = format!("model.layers.{l}");
                (
                    format!("{p}.input_layernorm.weight"),
                    format!("{p}.post_attention_layernorm.weight"),
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                    format!("{p}.self_attn.o_proj.weight"),
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                )
            })
            .collect();

        // Upload concatenated hidden [M, H] to device.
        let mut hidden_dev = self.to_device_flat_padded(&hidden, m, h, self.h_pad);
        // Residual-add ping-pong side (see the per-layer add sites).
        let mut hidden_side: usize = 0;

        // Batched-rope per-step setup: refresh the positions / write
        // offsets / scatter src ptr device arrays and gather the per-row
        // cos/sin table rows (the ragged graph route does the same
        // refresh, with the gathers captured in-graph).
        if rope_batch_ok {
            let mut ng = self.nograph.borrow_mut();
            let rb = ng
                .rope_batch
                .entry(m)
                .or_insert_with(|| self.new_rope_batch_state(m, stream));
            self.rope_batch_refresh(rb, m, positions, kv_caches);
            self.rope_batch_gather_rows(rb, m);
        }

        for layer in 0..cfg.num_layers {
            let (
                ref input_ln_name,
                ref post_ln_name,
                ref q_w_name,
                ref k_w_name,
                ref v_w_name,
                ref o_w_name,
                ref gate_w_name,
                ref up_w_name,
                ref down_w_name,
            ) = layer_names[layer];

            let input_ln_w_dev = self
                .norm_weights
                .get(input_ln_name)
                .expect("input_layernorm weight missing");
            // EAGLE taps (generic batch decode / spec verify rows).
            self.eagle_tap_layer(0, layer, &hidden_dev, m, self.h_pad, false);
            self.eagle_tap_layer(1, layer, &hidden_dev, m, self.h_pad, false);
            self.eagle_tap_layer(2, layer, &hidden_dev, m, self.h_pad, false);

            // Scratch variant (cached per (site, m) buffers): the plain
            // forward_device_fused does 3 api::zeros.sync_on + a trailing
            // stream.synchronize per call = 4 full pipeline drains x 2 norms
            // x 32 layers per step.  Bitwise-identical kernels.
            let normed_dev = {
                let mut ng = self.nograph.borrow_mut();
                let scratch = ng
                    .rms
                    .entry((0, m))
                    .or_insert_with(RmsnormScratch::empty);
                self.cutile_rmsnorm
                    .forward_device_fused_scratch(
                        stream,
                        hidden_dev.clone(),
                        input_ln_w_dev,
                        m,
                        h,
                        self.h_pad,
                        cfg.layer_norm_eps,
                        scratch,
                    )
                    .expect("batch RMSNorm failed")
            };

            // QKV projections [M, H] -> [M, Q_DIM] / [M, KV_DIM]
            // normed_dev is [m, h_pad] from forward_device_fused_scratch; row stride = h_pad.
            let q_dev = self.gemm_any_d2d_batch(&normed_dev, q_w_name, m, self.h_pad, SLOT_Q);
            let k_dev = self.gemm_any_d2d_batch(&normed_dev, k_w_name, m, self.h_pad, SLOT_K);
            let v_dev = self.gemm_any_d2d_batch(&normed_dev, v_w_name, m, self.h_pad, SLOT_V);
            // The next layer's site-0 rmsnorm reclaims this buffer via
            // Arc::try_unwrap -- drop our reference as soon as the last
            // consumer (the v GEMV's activation-row slice) is enqueued.
            drop(normed_dev);

            // RoPE + KV append: batched one-launch route, or the per-request
            // chain (each request has its own position).
            let kv_pad = next_pow2(kv_dim.div_ceil(BK) * BK);
            // Cached per-request row buffers (the fresh api::zeros per row
            // this replaces was m x 3 full stream syncs per layer).
            let row_bufs: Vec<NoGraphRowBufs> = {
                let mut ng = self.nograph.borrow_mut();
                ng.rows
                    .entry(m)
                    .or_insert_with(|| {
                        (0..m)
                            .map(|_| NoGraphRowBufs {
                                q_r: Arc::new(
                                    api::zeros::<f32>(&[self.q_pad])
                                        .sync_on(stream)
                                        .expect("q_r alloc"),
                                ),
                                k_r: Arc::new(
                                    api::zeros::<f32>(&[kv_pad])
                                        .sync_on(stream)
                                        .expect("k_r alloc"),
                                ),
                                v_r: Arc::new(
                                    api::zeros::<f32>(&[kv_pad])
                                        .sync_on(stream)
                                        .expect("v_r alloc"),
                                ),
                                q_rot: Arc::new(
                                    api::zeros::<f32>(&[q_dim])
                                        .sync_on(stream)
                                        .expect("q_rot alloc"),
                                ),
                                attn_out_r: Arc::new(
                                    api::zeros::<f32>(&[q_dim])
                                        .sync_on(stream)
                                        .expect("attn out_r alloc"),
                                ),
                            })
                            .collect()
                    })
                    .clone()
            };
            let mut q_rot_parts: Vec<Arc<cutile::tensor::Tensor<f32>>> = Vec::with_capacity(m);
            if !rope_batch_ok {
                for r in 0..m {
                    // Extract per-request Q/K/V slices via D->D memcpy into the
                    // cached row buffers (fully overwritten each layer in stream
                    // order; the pad tail beyond q_dim/kv_dim is never written and
                    // stays zero, matching the fresh zeros this replaced).
                    let q_r = &row_bufs[r].q_r;
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            q_r.device_pointer().cu_deviceptr(),
                            q_dev.device_pointer().cu_deviceptr() + (r * self.q_pad * 4) as u64,
                            q_dim,
                            stream,
                        )
                        .expect("q_r D->D");
                    }
                    let k_r = &row_bufs[r].k_r;
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            k_r.device_pointer().cu_deviceptr(),
                            k_dev.device_pointer().cu_deviceptr() + (r * kv_pad * 4) as u64,
                            kv_dim,
                            stream,
                        )
                        .expect("k_r D->D");
                    }
                    let v_r = &row_bufs[r].v_r;
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            v_r.device_pointer().cu_deviceptr(),
                            v_dev.device_pointer().cu_deviceptr() + (r * kv_pad * 4) as u64,
                            kv_dim,
                            stream,
                        )
                        .expect("v_r D->D");
                    }

                    let pos_r = [positions[r]];
                    let q_rot = self
                        .cutile_rope
                        .forward_device_scratch(
                            q_r,
                            &pos_r,
                            1,
                            n_heads,
                            head_dim,
                            cfg.rope_theta,
                            &mut self.q_rope_scratch.borrow_mut(),
                            stream,
                        )
                        .expect("batch Q RoPE failed");
                    let k_rot = self
                        .cutile_rope
                        .forward_device_scratch(
                            k_r,
                            &pos_r,
                            1,
                            n_kv_heads,
                            head_dim,
                            cfg.rope_theta,
                            &mut self.k_rope_scratch.borrow_mut(),
                            stream,
                        )
                        .expect("batch K RoPE failed");

                    kv_caches[r]
                        .append_device_gpu_only(layer, &k_rot, v_r, 1)
                        .expect("batch KV append failed");
                    // q_rot ALIASES the shared q_rope_scratch output buffer --
                    // copy it out NOW, before the next request's RoPE
                    // overwrites the scratch.  Deferring (pushing the alias
                    // and using it after the loop) made every request's
                    // attention run with the LAST request's Q (p24 A/B).
                    // Destination is the cached per-request q_rot buffer.
                    let q_rot_fresh = &row_bufs[r].q_rot;
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            q_rot_fresh.device_pointer().cu_deviceptr(),
                            q_rot.device_pointer().cu_deviceptr(),
                            q_dim,
                            stream,
                        )
                        .expect("q_rot D->D copy");
                    }
                    q_rot_parts.push(q_rot_fresh.clone());
                }
            }

            // Batch flash attention: one kernel launch, grid (n_heads, m).
            let attn_out_dev = if rope_batch_ok {
                // -- Batched-RoPE route: the ragged graph body's op sequence
                // on the SAME per-m RopeBatchState buffers (op-for-op
                // identity between generic and graph routes).
                let oda = self.oxide_decode_attn.as_ref().unwrap();
                let dtype = kv_caches[0].kv_dtype();
                let (q_rot_batch, k_src_dev, v_src_dev, offs_dev, v_base) = {
                    let mut ng = self.nograph.borrow_mut();
                    let rb = ng.rope_batch.get_mut(&m).unwrap();
                    let q_rot_batch = self
                        .cutile_rope
                        .forward_rows_batch(
                            &q_dev,
                            &rb.cos_rows,
                            &rb.sin_rows,
                            m,
                            n_heads,
                            head_dim,
                            self.q_pad,
                            &mut rb.q_z,
                            stream,
                        )
                        .expect("batch Q RoPE failed");
                    let _k_rot_batch = self
                        .cutile_rope
                        .forward_rows_batch(
                            &k_dev,
                            &rb.cos_rows,
                            &rb.sin_rows,
                            m,
                            n_kv_heads,
                            head_dim,
                            kv_pad,
                            &mut rb.k_z,
                            stream,
                        )
                        .expect("batch K RoPE failed");
                    (
                        q_rot_batch,
                        rb.k_src_ptrs.device_pointer().cu_deviceptr(),
                        rb.v_src_ptrs.device_pointer().cu_deviceptr(),
                        rb.d_write_offs.device_pointer().cu_deviceptr(),
                        rb.v_batch.device_pointer().cu_deviceptr(),
                    )
                };
                // V extraction: m D->D rows into the contiguous v_batch
                // staging (the scatter source).
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            v_base + (r * kv_dim * 4) as u64,
                            v_dev.device_pointer().cu_deviceptr() + (r * kv_pad * 4) as u64,
                            kv_dim,
                            stream,
                        )
                    }
                    .expect("batch rope route: v_batch D->D");
                }
                // Per-layer K/V run base ptrs + kv_lens (shared by the
                // scatter below and the attention kernel).
                let (k_ptrs_dev, v_ptrs_dev, kv_lens_dev) = {
                    let k_ptrs: Vec<u64> = kv_caches
                        .iter()
                        .map(|kvc| kvc.kv_device_base_ptrs(layer).0)
                        .collect();
                    let v_ptrs: Vec<u64> = kv_caches
                        .iter()
                        .map(|kvc| kvc.kv_device_base_ptrs(layer).1)
                        .collect();
                    let kv_lens: Vec<i32> =
                        kv_caches.iter().map(|kvc| (kvc.seq_len() + 1) as i32).collect();
                    let mut ng = self.nograph.borrow_mut();
                    let k_dev_arr = ng
                        .batch_k_ptrs
                        .entry(m)
                        .or_insert_with(|| {
                            Arc::new(
                                cutile::api::zeros::<u64>(&[m])
                                    .sync_on(stream)
                                    .expect("batch k_ptrs alloc"),
                            )
                        })
                        .clone();
                    let v_dev_arr = ng
                        .batch_v_ptrs
                        .entry(m)
                        .or_insert_with(|| {
                            Arc::new(
                                cutile::api::zeros::<u64>(&[m])
                                    .sync_on(stream)
                                    .expect("batch v_ptrs alloc"),
                            )
                        })
                        .clone();
                    let l_dev_arr = ng
                        .batch_kv_lens
                        .entry(m)
                        .or_insert_with(|| {
                            Arc::new(
                                cutile::api::zeros::<i32>(&[m])
                                    .sync_on(stream)
                                    .expect("batch kv_lens alloc"),
                            )
                        })
                        .clone();
                    ng.batch_k_stage.clear();
                    ng.batch_k_stage.extend_from_slice(&k_ptrs);
                    ng.batch_v_stage.clear();
                    ng.batch_v_stage.extend_from_slice(&v_ptrs);
                    ng.batch_kv_len_stage.clear();
                    ng.batch_kv_len_stage.extend_from_slice(&kv_lens);
                    unsafe {
                        cuda_core::memcpy_htod_async::<u64>(
                            k_dev_arr.device_pointer().cu_deviceptr(),
                            ng.batch_k_stage.as_ptr(),
                            m,
                            stream,
                        )
                    }
                    .expect("batch k_ptrs H2D");
                    unsafe {
                        cuda_core::memcpy_htod_async::<u64>(
                            v_dev_arr.device_pointer().cu_deviceptr(),
                            ng.batch_v_stage.as_ptr(),
                            m,
                            stream,
                        )
                    }
                    .expect("batch v_ptrs H2D");
                    unsafe {
                        cuda_core::memcpy_htod_async::<i32>(
                            l_dev_arr.device_pointer().cu_deviceptr(),
                            ng.batch_kv_len_stage.as_ptr(),
                            m,
                            stream,
                        )
                    }
                    .expect("batch kv_lens H2D");
                    (
                        k_dev_arr.device_pointer().cu_deviceptr(),
                        v_dev_arr.device_pointer().cu_deviceptr(),
                        l_dev_arr.device_pointer().cu_deviceptr(),
                    )
                };
                // KV append: per-row-offset batch scatter twins (the same
                // cast bit-math as the per-request append's cast + D2D --
                // probe-gated in bench-decode-ops).
                {
                    let kv_dim_u32 = kv_dim as u32;
                    let res = match dtype {
                        crate::cutile_kv_cache::KvDtype::F32 => self
                            .kv_scatter_write
                            .copy_m_with_per_row_offsets(
                                k_src_dev,
                                k_ptrs_dev,
                                offs_dev,
                                kv_dim_u32,
                                m as u32,
                                stream.cu_stream(),
                            )
                            .and_then(|_| {
                                self.kv_scatter_write.copy_m_with_per_row_offsets(
                                    v_src_dev,
                                    v_ptrs_dev,
                                    offs_dev,
                                    kv_dim_u32,
                                    m as u32,
                                    stream.cu_stream(),
                                )
                            }),
                        crate::cutile_kv_cache::KvDtype::F16 => self
                            .kv_scatter_write
                            .copy_m_with_per_row_offsets_f16(
                                k_src_dev,
                                k_ptrs_dev,
                                offs_dev,
                                kv_dim_u32,
                                m as u32,
                                stream.cu_stream(),
                            )
                            .and_then(|_| {
                                self.kv_scatter_write.copy_m_with_per_row_offsets_f16(
                                    v_src_dev,
                                    v_ptrs_dev,
                                    offs_dev,
                                    kv_dim_u32,
                                    m as u32,
                                    stream.cu_stream(),
                                )
                            }),
                        crate::cutile_kv_cache::KvDtype::E4M3 => self
                            .kv_scatter_write
                            .copy_m_with_per_row_offsets_e4m3(
                                k_src_dev,
                                k_ptrs_dev,
                                offs_dev,
                                kv_dim_u32,
                                m as u32,
                                stream.cu_stream(),
                            )
                            .and_then(|_| {
                                self.kv_scatter_write.copy_m_with_per_row_offsets_e4m3(
                                    v_src_dev,
                                    v_ptrs_dev,
                                    offs_dev,
                                    kv_dim_u32,
                                    m as u32,
                                    stream.cu_stream(),
                                )
                            }),
                    };
                    res.expect("batch rope route: KV scatter failed");
                }
                // Attention: the oxide batch kernel on the batched rope's
                // q_z output (no q_batch concat copies).
                let attn_out = {
                    let mut ng = self.nograph.borrow_mut();
                    ng.attn_out
                        .entry(m)
                        .or_insert_with(|| {
                            Arc::new(
                                cutile::api::zeros::<f32>(&[m * q_dim])
                                    .sync_on(stream)
                                    .expect("batch attn out alloc"),
                            )
                        })
                        .clone()
                };
                let res = match dtype {
                    crate::cutile_kv_cache::KvDtype::F16 => oda.forward_batch_d2d_ptrs_f16(
                        &attn_out,
                        &q_rot_batch,
                        k_ptrs_dev,
                        v_ptrs_dev,
                        kv_lens_dev,
                        m,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                    ),
                    crate::cutile_kv_cache::KvDtype::E4M3 => oda.forward_batch_d2d_ptrs_e4m3(
                        &attn_out,
                        &q_rot_batch,
                        k_ptrs_dev,
                        v_ptrs_dev,
                        kv_lens_dev,
                        m,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                    ),
                    crate::cutile_kv_cache::KvDtype::F32 => oda.forward_batch_d2d_ptrs(
                        &attn_out,
                        &q_rot_batch,
                        k_ptrs_dev,
                        v_ptrs_dev,
                        kv_lens_dev,
                        m,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        scale,
                    ),
                };
                res.expect("oxide_decode_attn_batch failed");
                attn_out
            } else if let Some(ref oda) = self.oxide_decode_attn {
                // Batch kernel dispatch: m >= 2 only (at m=1 the direct
                // per-request launch is a wash), uniform KV dtype across the
                // batch (pools never mix), and the dtype's batch twin present
                // in the PTX.  Anything else keeps the per-request path.
                let dtype = kv_caches[0].kv_dtype();
                let dtype_uniform = kv_caches.iter().all(|kvc| kvc.kv_dtype() == dtype);
                let batch_ok = m >= 2
                    && dtype_uniform
                    && match dtype {
                        crate::cutile_kv_cache::KvDtype::F16 => oda.has_batch_f16(),
                        crate::cutile_kv_cache::KvDtype::E4M3 => oda.has_batch_e4m3(),
                        crate::cutile_kv_cache::KvDtype::F32 => oda.has_batch(),
                    };
                if batch_ok {
                    let attn_out = {
                        let mut ng = self.nograph.borrow_mut();
                        ng.attn_out
                            .entry(m)
                            .or_insert_with(|| {
                                Arc::new(
                                    cutile::api::zeros::<f32>(&[m * q_dim])
                                        .sync_on(stream)
                                        .expect("batch attn out alloc"),
                                )
                            })
                            .clone()
                    };
                    // Collect per-request KV cache device pointers and kv_lens.
                    let k_ptrs: Vec<u64> = kv_caches
                        .iter()
                        .map(|kvc| {
                            kvc.kv_device_base_ptrs(layer).0
                        })
                        .collect();
                    let v_ptrs: Vec<u64> = kv_caches
                        .iter()
                        .map(|kvc| {
                            kvc.kv_device_base_ptrs(layer).1
                        })
                        .collect();
                    let kv_lens: Vec<i32> =
                        kv_caches.iter().map(|kvc| (kvc.seq_len() + 1) as i32).collect();

                    // Concatenate Q-rotated parts into one tensor for the batch kernel.
                    // q_rot_parts[r] is [q_dim], stack to [m * q_dim].
                    let q_batch = {
                        let mut ng = self.nograph.borrow_mut();
                        ng.q_batch
                            .entry(m)
                            .or_insert_with(|| {
                                Arc::new(
                                    cutile::api::zeros::<f32>(&[m * q_dim])
                                        .sync_on(stream)
                                        .expect("q_batch alloc"),
                                )
                            })
                            .clone()
                    };
                    // Copy each q_rot_parts[r] into q_batch at offset r*q_dim.
                    // Use D->D async memcpy via cutile.
                    for (r, q_r) in q_rot_parts.iter().enumerate() {
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                q_batch.device_pointer().cu_deviceptr() + (r * q_dim * 4) as u64,
                                q_r.device_pointer().cu_deviceptr(),
                                q_dim,
                                stream,
                            )
                            .expect("q_batch D->D copy");
                        }
                    }

                    // Stable per-m device arrays for the pointer/kv_len
                    // indirection, filled from grow-only host staging Vecs
                    // (async pageable copies need a stable source address --
                    // the kv_len_stage lesson).  Main-stream issue ordering
                    // guarantees the uploads land before this layer's kernel
                    // and after all prior kernels.
                    let (k_ptrs_dev, v_ptrs_dev, kv_lens_dev) = {
                        let mut ng = self.nograph.borrow_mut();
                        let k_dev = ng
                            .batch_k_ptrs
                            .entry(m)
                            .or_insert_with(|| {
                                Arc::new(
                                    cutile::api::zeros::<u64>(&[m])
                                        .sync_on(stream)
                                        .expect("batch k_ptrs alloc"),
                                )
                            })
                            .clone();
                        let v_dev = ng
                            .batch_v_ptrs
                            .entry(m)
                            .or_insert_with(|| {
                                Arc::new(
                                    cutile::api::zeros::<u64>(&[m])
                                        .sync_on(stream)
                                        .expect("batch v_ptrs alloc"),
                                )
                            })
                            .clone();
                        let l_dev = ng
                            .batch_kv_lens
                            .entry(m)
                            .or_insert_with(|| {
                                Arc::new(
                                    cutile::api::zeros::<i32>(&[m])
                                        .sync_on(stream)
                                        .expect("batch kv_lens alloc"),
                                )
                            })
                            .clone();
                        ng.batch_k_stage.clear();
                        ng.batch_k_stage.extend_from_slice(&k_ptrs);
                        ng.batch_v_stage.clear();
                        ng.batch_v_stage.extend_from_slice(&v_ptrs);
                        ng.batch_kv_len_stage.clear();
                        ng.batch_kv_len_stage.extend_from_slice(&kv_lens);
                        unsafe {
                            cuda_core::memcpy_htod_async::<u64>(
                                k_dev.device_pointer().cu_deviceptr(),
                                ng.batch_k_stage.as_ptr(),
                                m,
                                stream,
                            )
                        }
                        .expect("batch k_ptrs H2D");
                        unsafe {
                            cuda_core::memcpy_htod_async::<u64>(
                                v_dev.device_pointer().cu_deviceptr(),
                                ng.batch_v_stage.as_ptr(),
                                m,
                                stream,
                            )
                        }
                        .expect("batch v_ptrs H2D");
                        unsafe {
                            cuda_core::memcpy_htod_async::<i32>(
                                l_dev.device_pointer().cu_deviceptr(),
                                ng.batch_kv_len_stage.as_ptr(),
                                m,
                                stream,
                            )
                        }
                        .expect("batch kv_lens H2D");
                        (
                            k_dev.device_pointer().cu_deviceptr(),
                            v_dev.device_pointer().cu_deviceptr(),
                            l_dev.device_pointer().cu_deviceptr(),
                        )
                    };

                    // The kernel writes every (r, h) block's output directly
                    // into attn_out -- no per-request out_r buffers, no
                    // scatter copies.  Per-request independent (each block
                    // reads only its own request's K/V/kv_len) so batch
                    // composition invariance holds; the per-block math is
                    // the kpar kernel's verbatim, so output is bit-identical
                    // to the per-request path.
                    let attn_res = match dtype {
                        crate::cutile_kv_cache::KvDtype::F16 => oda.forward_batch_d2d_ptrs_f16(
                            &attn_out, &q_batch, k_ptrs_dev, v_ptrs_dev, kv_lens_dev, m,
                            n_heads, n_kv_heads, head_dim, scale,
                        ),
                        crate::cutile_kv_cache::KvDtype::E4M3 => oda.forward_batch_d2d_ptrs_e4m3(
                            &attn_out, &q_batch, k_ptrs_dev, v_ptrs_dev, kv_lens_dev, m,
                            n_heads, n_kv_heads, head_dim, scale,
                        ),
                        crate::cutile_kv_cache::KvDtype::F32 => oda.forward_batch_d2d_ptrs(
                            &attn_out, &q_batch, k_ptrs_dev, v_ptrs_dev, kv_lens_dev, m,
                            n_heads, n_kv_heads, head_dim, scale,
                        ),
                    };
                    attn_res.expect("oxide_decode_attn_batch failed");
                    attn_out
                } else {
                    // Fallback: run single-request attention M times.
                    let attn_out = {
                        let mut ng = self.nograph.borrow_mut();
                        ng.attn_out
                            .entry(m)
                            .or_insert_with(|| {
                                Arc::new(
                                    cutile::api::zeros::<f32>(&[m * q_dim])
                                        .sync_on(stream)
                                        .expect("batch attn fallback alloc"),
                                )
                            })
                            .clone()
                    };
                    for (r, q_rot) in q_rot_parts.iter().enumerate() {
                        let (k_base, v_base) = kv_caches[r].kv_device_base_ptrs(layer);
                        let kv_len_r = (kv_caches[r].seq_len() + 1) as i32;
                        // Write kv_len to d_kv_len for this request.
                        // STREAM-ORDERED async H2D on the main stream from a
                        // MODEL-OWNED per-request staging slot.  Two prior
                        // bugs shaped this: (1) the original async copy read
                        // a loop-iteration stack local that could be
                        // overwritten before the copy executed (garbage
                        // kv_len, OOB KV scans -- the pooled-ppl NaN); (2)
                        // c94572d's fix used memcpy_htod_sync, which runs on
                        // the NULL stream -- and every cuda-core stream is
                        // CU_STREAM_NON_BLOCKING, so a NULL-stream copy has
                        // NO ordering vs the main stream.  In an m >= 2 batch
                        // the loop's next H2D could execute while the
                        // previous request's attention kernel was still in
                        // flight, so that kernel read the WRONG kv_len and
                        // attended over a neighboring run's length -- wrong
                        // but plausible logits, firing only when the batch
                        // composition was m >= 2 and only when the race won
                        // (the 6-client A/B's cross-restart divergence;
                        // single-client runs never race).  Main-stream
                        // ordering makes the write land after all prior
                        // kernels and before this request's kernel; the
                        // per-request staging slot keeps the source stable
                        // even if the driver defers a pageable async copy.
                        let kv_bits = f32::from_bits(kv_len_r as u32);
                        {
                            let mut stage = self.kv_len_stage.borrow_mut();
                            if stage.len() <= r {
                                stage.resize(r + 1, 0.0);
                            }
                            stage[r] = kv_bits;
                            unsafe {
                                cuda_core::memcpy_htod_async::<f32>(
                                    self.d_kv_len.device_pointer().cu_deviceptr(),
                                    stage.as_ptr().add(r),
                                    1,
                                    stream,
                                )
                            }
                            .expect("batch d_kv_len H2D");
                        }
                        let out_r = &row_bufs[r].attn_out_r;
                        // K-parallel kernel (8 warps per head) -- the base
                        // single-warp kernel serialized the kv scan and
                        // dominated long-context steps (199 ms/step at
                        // kv~440, m=6 pre-kpar).  Per-request independent
                        // (own block, own kv_len/pointers) so composition
                        // invariance holds; used for every m.
                        // f16/e4m3 pools dispatch to the dtype twins (K/V
                        // read as raw bits, converted in-kernel).
                        let attn_res = if kv_caches[r].kv_f16() {
                            oda.forward_kpar_d2d_ptrs_f16(
                                &out_r, q_rot, k_base, v_base, &self.d_kv_len, n_heads,
                                n_kv_heads, head_dim, scale,
                            )
                        } else if kv_caches[r].kv_dtype()
                            == crate::cutile_kv_cache::KvDtype::E4M3
                        {
                            oda.forward_kpar_d2d_ptrs_e4m3(
                                &out_r, q_rot, k_base, v_base, &self.d_kv_len, n_heads,
                                n_kv_heads, head_dim, scale,
                            )
                        } else {
                            oda.forward_kpar_d2d_ptrs(
                                &out_r, q_rot, k_base, v_base, &self.d_kv_len, n_heads,
                                n_kv_heads, head_dim, scale,
                            )
                        };
                        attn_res.expect("batch attn single step failed");
                        // Copy out_r into attn_out at offset r*q_dim.
                        unsafe {
                            cuda_core::memcpy_dtod_async::<f32>(
                                attn_out.device_pointer().cu_deviceptr() + (r * q_dim * 4) as u64,
                                out_r.device_pointer().cu_deviceptr(),
                                q_dim,
                                stream,
                            )
                            .expect("attn_out D->D copy");
                        }
                    }
                    attn_out
                }
            } else {
                // cuTile fallback: run M sequential single-request attention calls.
                // Slower than the batch oxide kernel but correct on all hardware.
                let attn_out = {
                    let mut ng = self.nograph.borrow_mut();
                    ng.attn_out
                        .entry(m)
                        .or_insert_with(|| {
                            Arc::new(
                                cutile::api::zeros::<f32>(&[m * q_dim])
                                    .sync_on(stream)
                                    .expect("batch attn cutile fallback alloc"),
                            )
                        })
                        .clone()
                };
                for (r, q_rot) in q_rot_parts.iter().enumerate() {
                    // NOTE: this cuTile fallback consumes WHOLE-TENSOR pointers
                    // (pool start) -- pooled multi-client runs at non-zero
                    // base would read wrong rows.  The kernel is already
                    // documented-broken (corr 0.66, never exercised with
                    // oxide loaded); pooled batch caches require oxide
                    // attention (see forward_batch_mxfp4_inner_graph).
                    let (k_full, v_full) = kv_caches[r]
                            .kv_device_tensors(layer)
                            .expect("f16 pools require the oxide attention kernels");
                    let kv_len_r = (kv_caches[r].seq_len() + 1) as i32;
                    let attn_r = self
                        .flash_attn
                        .decode_attention_device_scratch(
                            q_rot,
                            &k_full,
                            &v_full,
                            kv_len_r as usize,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            scale,
                            stream,
                            &mut self.attn_out_scratch.borrow_mut(),
                        )
                        .expect("batch cutile attn failed");
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            attn_out.device_pointer().cu_deviceptr() + (r * q_dim * 4) as u64,
                            attn_r.device_pointer().cu_deviceptr(),
                            q_dim,
                            stream,
                        )
                        .expect("batch attn_out D->D");
                    }
                }
                attn_out
            };

            // O-projection [M, Q_DIM] -> [M, H]
            let attn_padded = self.attn_out_to_oproj_device_m(&attn_out_dev, q_dim, self.q_pad, m);
            // attn_padded is [m, q_pad] from attn_out_to_oproj_device_m; row stride = q_pad.
            let o_dev = self.gemm_any_d2d_batch(&attn_padded, o_w_name, m, self.q_pad, SLOT_O);

            // Post-attention residual add.  Ping-pong between two cached
            // [m * h_pad] buffers (keyed m) so the add kernel's output never
            // aliases its live input; the old `&mut None` allocated (full
            // stream sync) twice per layer.
            // o_dev is [m, h]; pad to h_pad for models with h != h_pad
            // (Qwen2.5) via the D->D path -- the raw operand fails the add
            // kernel's extent check.
            let o_padded =
                self.pad_rows_device(&o_dev, h, self.h_pad, m, &self.oproj_pad_scratch);
            hidden_dev = {
                let mut ng = self.nograph.borrow_mut();
                let scr = &mut ng.hidden.entry(m).or_insert([None, None])[hidden_side ^ 1];
                self.add_device_scratch(&hidden_dev, &o_padded, m * self.h_pad, scr)
            };
            hidden_side ^= 1;

            // Post-attention RMSNorm (scratch variant -- see the site-0 note).
            let post_ln_w_dev = self
                .norm_weights
                .get(post_ln_name)
                .expect("post_attention_layernorm weight missing");
            let normed2_dev = {
                let mut ng = self.nograph.borrow_mut();
                let scratch = ng
                    .rms
                    .entry((1, m))
                    .or_insert_with(RmsnormScratch::empty);
                self.cutile_rmsnorm
                    .forward_device_fused_scratch(
                        stream,
                        hidden_dev.clone(),
                        post_ln_w_dev,
                        m,
                        h,
                        self.h_pad,
                        cfg.layer_norm_eps,
                        scratch,
                    )
                    .expect("batch post-attn RMSNorm failed")
            };

            // FFN: gate/up/down projections.
            // normed2_dev is [m, h_pad]; row stride = h_pad.
            let gate_dev =
                self.gemm_any_d2d_batch(&normed2_dev, gate_w_name, m, self.h_pad, SLOT_GATE);
            let up_dev = self.gemm_any_d2d_batch(&normed2_dev, up_w_name, m, self.h_pad, SLOT_UP);
            drop(normed2_dev);

            // Gated multiply -- cuTile (GPU, no PCIe round-trip, any M).
            // Gemma GeGLU: GELU gating.  Cached per-m output scratch (the
            // plain silu_mul_device allocates + syncs per call).
            let gs_dev = if cfg.hidden_act == crate::config::HiddenAct::GeGLU {
                let mut ng = self.nograph.borrow_mut();
                let scr = ng.silu.entry(m).or_insert(None);
                self.cutile_elementwise
                    .gelu_mul_device_scratch(
                        &gate_dev,
                        &up_dev,
                        m,
                        cfg.intermediate_size,
                        scr,
                        &stream,
                    )
                    .expect("batch gelu_mul_device failed")
            } else {
                let mut ng = self.nograph.borrow_mut();
                let scr = ng.silu.entry(m).or_insert(None);
                self.cutile_elementwise
                    .silu_mul_device_scratch(
                        &gate_dev,
                        &up_dev,
                        m,
                        cfg.intermediate_size,
                        scr,
                        &stream,
                    )
                    .expect("batch silu_mul_device failed")
            };
            // Pad inter -> inter_pad if necessary (e.g. Llama-3.1-8B:
            // 14336->16384) -- on-device into a cached per-m buffer.  The
            // old path downloaded the whole [m, inter] tensor to the host
            // and re-uploaded it (2 blocking syncs + 2 PCIe crossings per
            // layer).  The buffer's pad tail is never written and stays
            // zero, exactly matching the host zero-fill it replaces.
            let inter_sz = cfg.intermediate_size;
            let gs_padded = if self.inter_pad == inter_sz {
                gs_dev
            } else {
                let padded = {
                    let mut ng = self.nograph.borrow_mut();
                    ng.inter_pad
                        .entry(m)
                        .or_insert_with(|| {
                            Arc::new(
                                api::zeros::<f32>(&[m * self.inter_pad])
                                    .sync_on(stream)
                                    .expect("gs inter pad alloc"),
                            )
                        })
                        .clone()
                };
                let src_base = gs_dev.device_pointer().cu_deviceptr();
                let dst_base = padded.device_pointer().cu_deviceptr();
                for r in 0..m {
                    unsafe {
                        cuda_core::memcpy_dtod_async::<f32>(
                            dst_base + (r * self.inter_pad * 4) as u64,
                            src_base + (r * inter_sz * 4) as u64,
                            inter_sz,
                            stream,
                        )
                        .expect("gs inter pad D->D");
                    }
                }
                drop(gs_dev);
                padded
            };
            // gs_padded is [m, inter_pad] (after silu + padding); row stride = inter_pad.
            let down_dev =
                self.gemm_any_d2d_batch(&gs_padded, down_w_name, m, self.inter_pad, SLOT_DOWN);

            let down_padded =
                self.pad_rows_device(&down_dev, h, self.h_pad, m, &self.down_pad_scratch);
            hidden_dev = {
                let mut ng = self.nograph.borrow_mut();
                let scr = &mut ng.hidden.entry(m).or_insert([None, None])[hidden_side ^ 1];
                self.add_device_scratch(&hidden_dev, &down_padded, m * self.h_pad, scr)
            };
            hidden_side ^= 1;
        }

        // Advance the host seq_len ONCE per step, after all layers: every
        // layer appends its own K/V tensor at the SAME token offset, so
        // advancing inside the layer loop skewed each layer's writes to
        // different positions and ran seq_len away at +num_layers per step
        // (found by the p24 streaming A/B: pool exhaustion + layer-skewed
        // KV garbage).  Mirrors the graph path's post-replay advance.
        for kvc in kv_caches.iter_mut().take(m) {
            kvc.advance_host_seq_len(1);
            kvc.mark_host_stale();
        }

        // Final norm (scratch variant -- see the site-0 note).
        let final_ln_w_dev = self
            .norm_weights
            .get("model.norm.weight")
            .expect("model.norm weight missing");
        let last_dev = {
            let mut ng = self.nograph.borrow_mut();
            let scratch = ng
                .rms
                .entry((2, m))
                .or_insert_with(RmsnormScratch::empty);
            self.cutile_rmsnorm
                .forward_device_fused_scratch(
                    stream,
                    hidden_dev,
                    final_ln_w_dev,
                    m,
                    h,
                    self.h_pad,
                    cfg.layer_norm_eps,
                    scratch,
                )
                .expect("batch final RMSNorm failed")
        };

        // LM head: [M, H] -> [M, vocab]
        // gemm_any_d2d_batch (NOT lm_head_gemm): lm_head_gemm dispatches
        // exact kpar at m==1 but MXFP4 tiled at m>1, making the logits
        // batch-composition dependent.  The batch fn's per-row GEMVs run
        // the same exact kernel for every row regardless of m --
        // composition-invariant, which the p24 streaming A/B requires.
        let logits_dev = self.gemm_any_d2d_batch(&last_dev, "lm_head.weight", m, self.h_pad, SLOT_LOGITS);

        // Greedy argmax / download tail shared with the ragged-graph route
        // (extracted verbatim -- same kernels, same semantics).
        self.finish_batch_outputs(&logits_dev, m, greedy)
    }
}
// ============================================================================
// EAGLE-3 speculative head (see engine/src/eagle.rs for the checkpoint side)
// ============================================================================
//
// The head's weights live in the SAME weight maps as the target's, under
// `eagle.*` names (Q6K matrices + f32 norms), so every GEMV/GEMM dispatch
// (`gemm_any_d2d_slot` / `gemm_any_d2d_batch`) and every kernel (oxide Q6K
// kpar GEMV, fused RMSNorm, table RoPE, oxide kpar decode attention, greedy
// argmax) is the production one.  The head's numerics are draft-only: they
// influence ACCEPTANCE LENGTH, never the emitted tokens (the verify is the
// target's own argmax -- the spec-equivalence gate).
//
// Alignment invariants (derived from the official SafeAILab EAGLE-3 loop):
//   * head KV row p has input (token at target position p+1, fused(h_p))
//     where h_p is the target's 3-layer hidden concat at position p;
//   * the fusion fc runs ONLY on target-provided hidden (rows sourced from
//     the taps); draft steps beyond the first feed the head's OWN pre-norm
//     layer output forward (no fc);
//   * after every cycle the head KV length is target_len - 1, and the
//     "carry" (raw 3-layer tap at position target_len - 1) seeds the next
//     cycle's first draft step and resync row 0.
impl CutileGpuModel {
    /// Write the rows of `src` (row stride `row_stride`, `m` rows, `h`
    /// valid elements per row) into tap layer `li` when `layer` is one of
    /// the configured tap layers.  No-op (single Option check) when the
    /// eagle head is not loaded.  Called at the TOP of the layer loop:
    /// `src` is the residual stream entering `layer` == HF
    /// hidden_states[layer] -- the official EAGLE-3 stash point.
    fn eagle_tap_layer(
        &self,
        li: usize,
        layer: usize,
        src: &Arc<Tensor<f32>>,
        m: usize,
        row_stride: usize,
        prefill: bool,
    ) {
        let Some(eg) = &self.eagle else { return };
        if eg.tap_layers.get(li).copied() != Some(layer) {
            return;
        }
        let max_rows = if prefill {
            EAGLE_PREFILL_TAP_MAX_ROWS
        } else {
            EAGLE_TAP_MAX_ROWS
        };
        if m == 0 || m > max_rows {
            eg.tap_rows.set(0);
            return;
        }
        let bufs = if prefill {
            &eg.tap_prefill
        } else {
            &eg.tap_decode
        };
        let dst = &bufs[li];
        let h = eg.h;
        let stream = self.matmul.stream();
        let src_base = src.device_pointer().cu_deviceptr();
        let dst_base = dst.device_pointer().cu_deviceptr();
        for r in 0..m {
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    dst_base + (r * h * 4) as u64,
                    src_base + (r * row_stride * 4) as u64,
                    h,
                    stream,
                )
            }
            .expect("eagle tap D->D copy failed");
        }
        eg.tap_rows.set(m);
    }

    /// Upload an EAGLE-3 head (host weights from `eagle.rs`) under the
    /// `eagle.*` weight namespace.  Matrices are quantized to Q6K on the
    /// host (draft-only numerics) so the decode GEMVs ride the oxide kpar
    /// kernel; the embed table stays bf16 on the host for per-row gathers.
    /// Must be called BEFORE serving (allocates the tap buffers the decode
    /// graphs capture references to).
    pub fn eagle_upload(&mut self, w: crate::eagle::Eagle3Weights) -> Result<(), String> {
        if self.is_hybrid {
            return Err("eagle: hybrid models are v1-unsupported (host-bridged layers are not capturable)".into());
        }
        if self.eagle.is_some() {
            return Err("eagle: head already loaded".into());
        }
        let cfg = w.cfg;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        if h != self.config.hidden_size
            || q_dim != self.config.num_attention_heads * self.config.head_dim
            || self.h_pad != h
            || self.q_pad != q_dim
        {
            return Err(format!(
                "eagle: head/target geometry mismatch (h {} vs {}, q_dim {} vs {})",
                h,
                self.config.hidden_size,
                q_dim,
                self.config.num_attention_heads * self.config.head_dim
            ));
        }
        if (cfg.rope_theta - self.config.rope_theta).abs() > 1.0 {
            return Err(format!(
                "eagle: head rope_theta {} != target {} (the head shares the target's RoPE table)",
                cfg.rope_theta, self.config.rope_theta
            ));
        }
        if !cfg.norm_before_residual {
            return Err("eagle: only norm_before_residual=true heads are supported".into());
        }

        let stream = self.matmul.stream();
        // TEMPURA_EAGLE_F32=1: upload the head UNQUANTIZED (f32 GEMV path)
        // -- the structure-vs-quantization bisect for draft-quality bugs.
        let f32_mode = std::env::var("TEMPURA_EAGLE_F32").as_deref() == Ok("1");
        let mut up_q6k = |name: &str, data: &[f32], n: usize, k: usize| -> Result<(), String> {
            if f32_mode {
                Self::upload(
                    &self.matmul,
                    &mut self.device_weights,
                    name,
                    data,
                    n,
                    k,
                )
                .map_err(|e| format!("eagle: upload {name}: {e}"))?;
                return Ok(());
            }
            let bytes = crate::eagle::quantize_q6k_host(data, n, k);
            Self::upload_q6k_bytes(stream, &mut self.device_weights_q6k, name, &bytes, n, k)
                .map_err(|e| format!("eagle: upload {name}: {e}"))
        };
        up_q6k("eagle.fc.weight", &w.fc, h, 3 * h)?;
        up_q6k("eagle.q.weight", &w.q_proj, q_dim, 2 * h)?;
        up_q6k("eagle.k.weight", &w.k_proj, kv_dim, 2 * h)?;
        up_q6k("eagle.v.weight", &w.v_proj, kv_dim, 2 * h)?;
        up_q6k("eagle.o.weight", &w.o_proj, h, q_dim)?;
        up_q6k("eagle.gate.weight", &w.gate_proj, inter, h)?;
        up_q6k("eagle.up.weight", &w.up_proj, inter, h)?;
        up_q6k("eagle.down.weight", &w.down_proj, h, inter)?;
        up_q6k("eagle.lm_head.weight", &w.lm_head, cfg.draft_vocab_size, h)?;
        for (field, data) in &w.norms {
            Self::upload_norm_weight(
                stream,
                &mut self.norm_weights,
                &format!("eagle.{field}.weight"),
                data,
                h,
                self.h_pad,
            )
            .map_err(|e| format!("eagle: norm upload: {e}"))?;
        }

        let alloc_f32 = |n: usize| -> Arc<Tensor<f32>> {
            Arc::new(
                api::zeros::<f32>(&[n])
                    .sync_on(stream)
                    .expect("eagle scratch alloc"),
            )
        };
        let h_pad = self.h_pad;
        let kv_pad = next_pow2(kv_dim.div_ceil(BK) * BK);
        let tap_decode = [
            alloc_f32(EAGLE_TAP_MAX_ROWS * h),
            alloc_f32(EAGLE_TAP_MAX_ROWS * h),
            alloc_f32(EAGLE_TAP_MAX_ROWS * h),
        ];
        let tap_prefill = [
            alloc_f32(EAGLE_PREFILL_TAP_MAX_ROWS * h),
            alloc_f32(EAGLE_PREFILL_TAP_MAX_ROWS * h),
            alloc_f32(EAGLE_PREFILL_TAP_MAX_ROWS * h),
        ];
        let argmax_out = Arc::new(
            api::zeros::<u32>(&[2])
                .sync_on(stream)
                .expect("eagle argmax out alloc"),
        );
        self.eagle = Some(EagleGpuState {
            cfg,
            h,
            h_pad,
            q_dim,
            q_pad: self.q_pad,
            kv_dim,
            kv_pad,
            inter,
            inter_pad: self.inter_pad,
            embed_bf16: w.embed_bf16,
            d2t: w.d2t,
            tap_decode,
            tap_prefill,
            tap_layers: crate::eagle::Eagle3Config::tap_layers(self.config.num_layers),
            tap_rows: Cell::new(0),
            s_embed: alloc_f32(h_pad),
            s_cat: alloc_f32(2 * h_pad),
            s_q: alloc_f32(self.q_pad),
            s_k: alloc_f32(kv_pad),
            s_v: alloc_f32(kv_pad),
            s_attn_out: alloc_f32(q_dim),
            s_hidden: [alloc_f32(h_pad), alloc_f32(h_pad)],
            s_res: alloc_f32(h_pad),
            s_gate: alloc_f32(inter),
            s_fc_in: alloc_f32(3 * h),
            s_t_hidden_row: alloc_f32(h_pad),
            d_kv_len: alloc_f32(1),
            argmax_out,
            t_embed: RefCell::new(HashMap::new()),
            t_cat: RefCell::new(HashMap::new()),
            t_fc_in: RefCell::new(HashMap::new()),
            t_hidden: RefCell::new(HashMap::new()),
            t_res: RefCell::new(HashMap::new()),
            t_o_pad: RefCell::new(HashMap::new()),
            t_norm_scratch: RefCell::new(HashMap::new()),
            t_norm2_scratch: RefCell::new(HashMap::new()),
            t_silu: RefCell::new(HashMap::new()),
            t_add1: RefCell::new(HashMap::new()),
            t_add2: RefCell::new(HashMap::new()),
        });
        eprintln!(
            "[eagle] head loaded: {} layer, h={h}, draft vocab {}, taps at layers {:?} \
             (Q6K host-quantized, ~{} MB device)",
            1,
            cfg.draft_vocab_size,
            crate::eagle::Eagle3Config::tap_layers(self.config.num_layers),
            (w.fc.len() + w.q_proj.len() + w.k_proj.len() + w.v_proj.len() + w.o_proj.len()
                + w.gate_proj.len()
                + w.up_proj.len()
                + w.down_proj.len()
                + w.lm_head.len())
                * 210
                / 256
                / (1024 * 1024),
        );
        Ok(())
    }

    pub fn eagle_loaded(&self) -> bool {
        self.eagle.is_some()
    }

    /// Rows held by the most recent decode-class tap write (0 = skipped /
    /// stale -- the batch was too large).
    pub fn eagle_tap_rows(&self) -> usize {
        self.eagle.as_ref().map(|e| e.tap_rows.get()).unwrap_or(0)
    }

    /// One head row: input (token embedding, fused-or-carried hidden) at
    /// head-KV position `pos`, appending one K/V row.  Returns the layer's
    /// pre-norm output hidden (`hidden_buf` index to alternate callers).
    /// With `logits`, also runs final norm + lm_head + device argmax and
    /// returns the mapped TARGET-vocab token.
    ///
    /// All ops are enqueued async on the shared stream (eager -- the head
    /// never runs inside a CUDA graph capture); the caller syncs before
    /// reading host results.
    fn eagle_head_row(
        &self,
        eg: &EagleGpuState,
        token: u32,
        hidden_in: &Arc<Tensor<f32>>,
        pos: u32,
        kv: &mut CutileKvCache,
        hidden_buf: usize,
        logits: bool,
    ) -> Option<u32> {
        let stream = self.matmul.stream();
        let h = eg.h;
        let h_pad = eg.h_pad;
        let n_heads = eg.cfg.num_attention_heads;
        let n_kv_heads = eg.cfg.num_key_value_heads;
        let head_dim = eg.cfg.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let eps = eg.cfg.rms_norm_eps;

        // Embed row (host bf16 gather -> staging [h_pad]).
        {
            let row = crate::eagle::Eagle3Weights::embed_row_raw(&eg.embed_bf16, token, h);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    eg.s_embed.device_pointer().cu_deviceptr(),
                    row.as_ptr(),
                    h_pad,
                    stream,
                )
            }
            .expect("eagle embed H2D");
        }

        // hidden_norm(hidden_in) -- norm_before_residual: the residual IS
        // the normed hidden.
        let hidden_w = self.norm_weights.get("eagle.hidden_norm.weight")?;
        let hidden_n = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                hidden_in.clone(),
                hidden_w,
                1,
                h,
                h_pad,
                eps,
                &mut self.pre_attn_norm_scratch.borrow_mut(),
            )
            .expect("eagle hidden_norm failed");
        unsafe {
            cuda_core::memcpy_dtod_async::<f32>(
                eg.s_res.device_pointer().cu_deviceptr(),
                hidden_n.device_pointer().cu_deviceptr(),
                h_pad,
                stream,
            )
            .expect("eagle residual copy");
        }

        // embeds = input_layernorm(embed); cat = [embeds | hidden_n].
        let input_ln_w = self.norm_weights.get("eagle.input_layernorm.weight")?;
        if std::env::var("TEMPURA_EAGLE_TRACE").is_ok() {
            eprintln!("[eagle] head_row tok={token} pos={pos} logits={logits}");
        }
        let embeds_n = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                eg.s_embed.clone(),
                input_ln_w,
                1,
                h,
                h_pad,
                eps,
                &mut self.attn_post_norm_scratch.borrow_mut(),
            )
            .expect("eagle input_layernorm failed");
        {
            let cat_base = eg.s_cat.device_pointer().cu_deviceptr();
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    cat_base,
                    embeds_n.device_pointer().cu_deviceptr(),
                    h_pad,
                    stream,
                )
                .expect("eagle cat embed half");
                cuda_core::memcpy_dtod_async::<f32>(
                    cat_base + (h_pad * 4) as u64,
                    hidden_n.device_pointer().cu_deviceptr(),
                    h_pad,
                    stream,
                )
                .expect("eagle cat hidden half");
            }
        }
        let cat_r2: Arc<Tensor<f32>> = eg
            .s_cat
            .clone()
            .reshape(&[1, 2 * h_pad])
            .expect("eagle cat reshape")
            .into();

        // q / k / v GEMVs ([1, 2h] -> q_dim / kv_dim).  The m=1 kpar GEMV
        // returns the SHARED kpar output scratch -- each result must be
        // copied into its stable row buffer BEFORE the next GEMV runs
        // (running all three first handed every copy the LAST result:
        // q == k == v, attention garbage -- found via the stage dump).
        unsafe {
            let q_dev = self.gemm_any_d2d_slot(&cat_r2, "eagle.q.weight", 1, SLOT_EAGLE_Q);
            cuda_core::memcpy_dtod_async::<f32>(
                eg.s_q.device_pointer().cu_deviceptr(),
                q_dev.device_pointer().cu_deviceptr(),
                eg.q_dim,
                stream,
            )
            .expect("eagle q row copy");
            let k_dev = self.gemm_any_d2d_slot(&cat_r2, "eagle.k.weight", 1, SLOT_EAGLE_K);
            cuda_core::memcpy_dtod_async::<f32>(
                eg.s_k.device_pointer().cu_deviceptr(),
                k_dev.device_pointer().cu_deviceptr(),
                eg.kv_dim,
                stream,
            )
            .expect("eagle k row copy");
            let v_dev = self.gemm_any_d2d_slot(&cat_r2, "eagle.v.weight", 1, SLOT_EAGLE_V);
            cuda_core::memcpy_dtod_async::<f32>(
                eg.s_v.device_pointer().cu_deviceptr(),
                v_dev.device_pointer().cu_deviceptr(),
                eg.kv_dim,
                stream,
            )
            .expect("eagle v row copy");
        }

        // RoPE (table-gather graph-stable path, like the decode inner).
        // rope_rows_graph_ready gathers the cos/sin row for the position
        // in d_positions (NOT the hint) -- upload the head's position
        // first (every target graph replay re-uploads its own position,
        // so clobbering the buffer between replays is stream-ordered
        // safe).
        {
            let bits = f32::from_bits(pos);
            let mut stage = self.kv_len_stage.borrow_mut();
            stage.clear();
            stage.push(bits);
            unsafe {
                cuda_core::memcpy_htod_async::<f32>(
                    self.d_positions.device_pointer().cu_deviceptr(),
                    stage.as_ptr(),
                    1,
                    stream,
                )
            }
            .expect("eagle d_positions H2D");
        }
        let rope_graph = self.rope_rows_graph_ready(pos);
        let q_rot = if rope_graph {
            self.cutile_rope
                .forward_device_scratch_graph(
                    &eg.s_q,
                    n_heads,
                    head_dim,
                    &self.d_rope_cos_row,
                    &self.d_rope_sin_row,
                    &mut self.q_rope_scratch.borrow_mut(),
                    stream,
                )
                .expect("eagle Q RoPE failed")
        } else {
            self.cutile_rope
                .forward_device_scratch(
                    &eg.s_q,
                    &[pos],
                    1,
                    n_heads,
                    head_dim,
                    self.config.rope_theta,
                    &mut self.q_rope_scratch.borrow_mut(),
                    stream,
                )
                .expect("eagle Q RoPE failed")
        };
        let k_rot = if rope_graph {
            self.cutile_rope
                .forward_device_scratch_graph(
                    &eg.s_k,
                    n_kv_heads,
                    head_dim,
                    &self.d_rope_cos_row,
                    &self.d_rope_sin_row,
                    &mut self.k_rope_scratch.borrow_mut(),
                    stream,
                )
                .expect("eagle K RoPE failed")
        } else {
            self.cutile_rope
                .forward_device_scratch(
                    &eg.s_k,
                    &[pos],
                    1,
                    n_kv_heads,
                    head_dim,
                    self.config.rope_theta,
                    &mut self.k_rope_scratch.borrow_mut(),
                    stream,
                )
                .expect("eagle K RoPE failed")
        };

        // KV append + attention (kpar over the head's own run).  The
        // append is device-only; advance the host counter PER ROW so this
        // row's attention (and the next row's) sees the true length --
        // batching the advance at the end left every row attending a
        // stale kv_len (0 during the whole prefill -- the head never saw
        // its KV; found via the teacher-forced accuracy probe).
        kv.append_device_gpu_only(0, &k_rot, &eg.s_v, 1)
            .expect("eagle KV append failed");
        kv.advance_host_seq_len(1);
        kv.mark_host_stale();
        let oda = self.oxide_decode_attn.as_ref()?;
        let kv_len = kv.seq_len();
        {
            // Model-owned staging slot for the pageable async H2D (the
            // kv_len_stage lesson: a stack-local source can be overwritten
            // before the copy executes).
            let bits = f32::from_bits(kv_len as u32);
            {
                let mut stage = self.kv_len_stage.borrow_mut();
                stage.clear();
                stage.push(bits);
                unsafe {
                    cuda_core::memcpy_htod_async::<f32>(
                        eg.d_kv_len.device_pointer().cu_deviceptr(),
                        stage.as_ptr(),
                        1,
                        stream,
                    )
                }
                .expect("eagle d_kv_len H2D");
            }
        }
        let (k_base, v_base) = kv.kv_device_base_ptrs(0);
        if kv.kv_f16() {
            oda.forward_kpar_d2d_ptrs_f16(
                &eg.s_attn_out,
                &q_rot,
                k_base,
                v_base,
                &eg.d_kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
            )
        } else if kv.kv_dtype() == crate::cutile_kv_cache::KvDtype::E4M3 {
            oda.forward_kpar_d2d_ptrs_e4m3(
                &eg.s_attn_out,
                &q_rot,
                k_base,
                v_base,
                &eg.d_kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
            )
        } else {
            oda.forward_kpar_d2d_ptrs(
                &eg.s_attn_out,
                &q_rot,
                k_base,
                v_base,
                &eg.d_kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
            )
        }
        .expect("eagle decode attention failed");

        // o-proj ([1, q_pad] -> h), pad to h_pad, residual add.
        let attn_r2: Arc<Tensor<f32>> = eg
            .s_attn_out
            .clone()
            .reshape(&[1, eg.q_pad])
            .expect("eagle attn reshape")
            .into();
        let o_dev = self.gemm_any_d2d_slot(&attn_r2, "eagle.o.weight", 1, SLOT_EAGLE_O);
        let o_padded = self.pad_rows_device(&o_dev, h, h_pad, 1, &self.oproj_pad_scratch);
        let o_flat: Arc<Tensor<f32>> = if o_padded.size() == h_pad {
            o_padded
                .clone()
                .reshape(&[h_pad])
                .expect("eagle o reshape")
                .into()
        } else {
            o_padded.clone()
        };
        let hidden1 = self.add_device_scratch(
            &eg.s_res,
            &o_flat,
            h_pad,
            &mut self.post_attn_add_scratch.borrow_mut(),
        );

        // post_attention_layernorm + FFN.
        let normed2 = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                hidden1.clone(),
                self.norm_weights.get("eagle.post_attention_layernorm.weight")?,
                1,
                h,
                h_pad,
                eps,
                &mut self.post_attn_norm_scratch.borrow_mut(),
            )
            .expect("eagle post_attention_layernorm failed");
        // Same shared-scratch discipline for gate/up: gate is staged out
        // before the up GEMV overwrites the kpar output.
        let gate_dev = self.gemm_any_d2d_slot(&normed2, "eagle.gate.weight", 1, SLOT_EAGLE_GATE);
        unsafe {
            cuda_core::memcpy_dtod_async::<f32>(
                eg.s_gate.device_pointer().cu_deviceptr(),
                gate_dev.device_pointer().cu_deviceptr(),
                eg.inter,
                stream,
            )
        }
        .expect("eagle gate staging copy");
        let up_dev = self.gemm_any_d2d_slot(&normed2, "eagle.up.weight", 1, SLOT_EAGLE_UP);
        let gs_dev = self
            .cutile_elementwise
            .silu_mul_device_scratch(
                &eg.s_gate,
                &up_dev,
                1,
                eg.inter,
                &mut self.silu_out_scratch.borrow_mut(),
                &stream,
            )
            .expect("eagle silu_mul failed");
        let gs_padded = if eg.inter_pad == eg.inter {
            gs_dev
        } else {
            let padded: Arc<Tensor<f32>> = {
                let mut bufs = eg.t_o_pad.borrow_mut();
                match bufs.get(&0usize) {
                    Some(b) => b.clone(),
                    None => {
                        let b = Arc::new(
                            api::zeros::<f32>(&[eg.inter_pad])
                                .sync_on(stream)
                                .expect("eagle inter pad alloc"),
                        );
                        bufs.insert(0, b.clone());
                        b
                    }
                }
            };
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    padded.device_pointer().cu_deviceptr(),
                    gs_dev.device_pointer().cu_deviceptr(),
                    eg.inter,
                    stream,
                )
            }
            .expect("eagle inter pad copy");
            padded
        };
        let gs_r2: Arc<Tensor<f32>> = gs_padded
            .clone()
            .reshape(&[1, eg.inter_pad])
            .expect("eagle gs reshape")
            .into();
        let down_dev = self.gemm_any_d2d_slot(&gs_r2, "eagle.down.weight", 1, SLOT_EAGLE_DOWN);
        let down_flat: Arc<Tensor<f32>> = if down_dev.size() == h_pad {
            down_dev
                .clone()
                .reshape(&[h_pad])
                .expect("eagle down reshape")
                .into()
        } else {
            // Oversized shared kpar scratch: the add reads only h_pad.
            down_dev.clone()
        };
        let hidden_out = &eg.s_hidden[hidden_buf];
        {
            // hidden_out = hidden1 + down, into the caller's ping-pong buf.
            let mut scr = eg.t_add2.borrow_mut();
            let s = scr.entry(0usize).or_insert(None);
            let added =
                self.add_device_scratch(&hidden1, &down_flat, h_pad, s);
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    hidden_out.device_pointer().cu_deviceptr(),
                    added.device_pointer().cu_deviceptr(),
                    h_pad,
                    stream,
                )
            }
            .expect("eagle hidden_out copy");
        }

        if !logits {
            return None;
        }
        // Final norm + lm_head over the DRAFT vocab + device argmax.
        let normed_final = self
            .cutile_rmsnorm
            .forward_device_fused_scratch(
                stream,
                hidden_out.clone(),
                self.norm_weights.get("eagle.norm.weight")?,
                1,
                h,
                h_pad,
                eps,
                &mut self.final_norm_scratch.borrow_mut(),
            )
            .expect("eagle final norm failed");
        let logits_dev =
            self.gemm_any_d2d_slot(&normed_final, "eagle.lm_head.weight", 1, SLOT_EAGLE_LOGITS);
        let ga = self.greedy_argmax.as_ref()?;
        unsafe {
            cuda_core::sys::cuMemsetD32Async(
                eg.argmax_out.device_pointer().cu_deviceptr(),
                0,
                2,
                stream.cu_stream(),
            );
        }
        ga.launch_ptr(
            logits_dev.device_pointer().cu_deviceptr(),
            eg.argmax_out.device_pointer().cu_deviceptr(),
            eg.cfg.draft_vocab_size,
        )
        .expect("eagle argmax launch");
        let tokens = Arc::clone(&eg.argmax_out)
            .to_host_vec()
            .sync_on(stream)
            .expect("eagle argmax download");
        let d = tokens[0] as usize;
        if d >= eg.d2t.len() {
            return None;
        }
        Some((d as i64 + eg.d2t[d]) as u32)
    }

    /// Fuse `m` raw 3-layer tap rows into the hidden inputs: fc input
    /// [m, 3h] assembled from `sources` (row r: 3 device pointers of h
    /// elements each), then ONE batched fc pass via the per-row GEMV loop.
    /// Returns [m, h] fused hidden (row stride h -- the cat assembly pads).
    fn eagle_fc_rows(
        &self,
        eg: &EagleGpuState,
        m: usize,
        sources: &[[u64; 3]],
    ) -> Option<Arc<Tensor<f32>>> {
        let stream = self.matmul.stream();
        let h = eg.h;
        // The Q6K GEMV requires K padded to a power of two (12288 ->
        // 16384); the zero tail is never read by the kernel's k_blocks
        // range but satisfies the reshape extent check.
        let k_pad = next_pow2(3 * h);
        let fc_in = {
            let mut t = eg.t_fc_in.borrow_mut();
            match t.get(&m) {
                Some(b) => b.clone(),
                None => {
                    let b = Arc::new(
                        api::zeros::<f32>(&[m * k_pad])
                            .sync_on(stream)
                            .expect("eagle fc_in alloc"),
                    );
                    t.insert(m, b.clone());
                    b
                }
            }
        };
        let dst = fc_in.device_pointer().cu_deviceptr();
        for r in 0..m {
            for li in 0..3 {
                unsafe {
                    cuda_core::memcpy_dtod_async::<f32>(
                        dst + (r * k_pad + li * h) as u64 * 4,
                        sources[r][li],
                        h,
                        stream,
                    )
                }
                .expect("eagle fc_in assembly");
            }
        }
        let fc_r2: Arc<Tensor<f32>> = fc_r2_helper(&fc_in, m, k_pad);
        let fused = self.gemm_any_d2d_batch(&fc_r2, "eagle.fc.weight", m, k_pad, SLOT_EAGLE_FC);
        Some(fused)
    }

    /// Teacher-forced batch of head rows (head prefill chunk / post-verify
    /// resync): row r inputs (tokens[r], fused(sources[r])) at head-KV
    /// position positions[r]; rows append to `kv`.  No logits (the outputs
    /// are never needed -- the next cycle re-conditions on target taps).
    fn eagle_teacher_rows(
        &self,
        eg: &EagleGpuState,
        tokens: &[u32],
        sources: &[[u64; 3]],
        positions: &[u32],
        kv: &mut CutileKvCache,
        anchor: &Arc<Tensor<f32>>,
    ) -> Option<()> {
        let m = tokens.len();
        if m == 0 {
            return Some(());
        }
        // append_device_gpu_only does not touch the host seq_len counter
        // (the decode callers advance it themselves) -- grow for the whole
        // batch and advance below.
        kv.ensure_capacity(kv.seq_len() + m)
            .expect("eagle teacher_rows: head KV growth failed");
        let stream = self.matmul.stream();
        let h = eg.h;
        let h_pad = eg.h_pad;
        // Embeds [m, h_pad].
        let mut embeds = vec![0.0f32; m * h_pad];
        for (r, &tok) in tokens.iter().enumerate() {
            let row = crate::eagle::Eagle3Weights::embed_row_raw(&eg.embed_bf16, tok, h);
            embeds[r * h_pad..r * h_pad + h].copy_from_slice(&row);
        }
        let embed_dev = {
            let mut t = eg.t_embed.borrow_mut();
            match t.get(&m) {
                Some(b) => b.clone(),
                None => {
                    let b = Arc::new(
                        api::zeros::<f32>(&[m * h_pad])
                            .sync_on(stream)
                            .expect("eagle t_embed alloc"),
                    );
                    t.insert(m, b.clone());
                    b
                }
            }
        };
        unsafe {
            cuda_core::memcpy_htod_async::<f32>(
                embed_dev.device_pointer().cu_deviceptr(),
                embeds.as_ptr(),
                m * h_pad,
                stream,
            )
        }
        .expect("eagle t_embed H2D");

        let fused = self.eagle_fc_rows(eg, m, sources)?;

        // Per-row head forwards (per-row ops keep the m=1 scratch and the
        // exact per-row kernels; the m-row GEMM batching is not worth the
        // composition risk for a once-per-cycle cost).
        for r in 0..m {
            // Stage row r's fused hidden ([h] of the [m, h] fused output)
            // into the dedicated row buffer; the pad tail stays zero.
            unsafe {
                cuda_core::memcpy_dtod_async::<f32>(
                    eg.s_t_hidden_row.device_pointer().cu_deviceptr(),
                    fused.device_pointer().cu_deviceptr() + (r * h * 4) as u64,
                    h,
                    stream,
                )
            }
            .expect("eagle t_hidden row stage");
            let hidden_row: Arc<Tensor<f32>> = eg.s_t_hidden_row.clone();
            let _ = self.eagle_head_row(
                eg,
                tokens[r],
                &hidden_row,
                positions[r],
                kv,
                0,
                false,
            );
        }
        // (per-row host seq_len advancement happens inside head_row)
        // Anchor: the LAST row's pre-norm output hidden -- the next draft
        // step's conditioning (feature-level autoregression).
        unsafe {
            cuda_core::memcpy_dtod_async::<f32>(
                anchor.device_pointer().cu_deviceptr(),
                eg.s_hidden[0].device_pointer().cu_deviceptr(),
                eg.h,
                stream,
            )
        }
        .expect("eagle anchor write");
        Some(())
    }

    /// The K-step draft cycle for one solo session.  `carry` holds the raw
    /// 3-layer tap at position `base - 1`; step 0 fuses it through the fc,
    /// steps 1.. feed the head's own pre-norm output forward.  Returns the
    /// mapped (target-vocab) proposals.
    pub fn eagle_draft_cycle(
        &self,
        kv: &mut CutileKvCache,
        anchor: &Arc<Tensor<f32>>,
        first_token: u32,
        base: usize,
        k: usize,
    ) -> Option<Vec<u32>> {
        let eg = self.eagle.as_ref()?;
        // Draft step j sits at head row base+j (input token_{base+j}, the
        // anchor/own hidden), predicting token_{base+j+1}.  NO fc: the
        // fusion runs only on target-provided hidden states; drafting
        // feeds the head's own pre-norm output forward.
        let shift = eagle_pos_shift();
        let mut proposals = Vec::with_capacity(k);
        let mut token = first_token;
        let mut hidden: Arc<Tensor<f32>> = anchor.clone();
        for j in 0..k {
            let pos = (base + j + shift) as u32;
            let mapped = self.eagle_head_row(eg, token, &hidden, pos, kv, j & 1, true)?;
            proposals.push(mapped);
            token = mapped;
            // Next step's hidden: this step's pre-norm output (ping-pong).
            hidden = eg.s_hidden[j & 1].clone();
        }
        // (per-row host seq_len advancement happens inside head_row; the
        // caller rolls the run back to base before the resync rewrites
        // the accepted prefix)
        self.matmul.stream().synchronize().ok()?;
        Some(proposals)
    }

    /// Post-verify head maintenance for one solo session: resync rows
    /// base-1 .. base+n_em-2 with the TRUE conditioning (tokens
    /// [prev_last, emitted[0..n_em-2]], hiddens [carry, verify tap rows
    /// 0..n_em-2]) and refresh the carry to verify tap row n_em-1.
    /// `emitted` is the full emitted token list of this cycle (len n_em).
    pub fn eagle_post_verify(
        &self,
        kv: &mut CutileKvCache,
        anchor: &Arc<Tensor<f32>>,
        prev_last: u32,
        emitted: &[u32],
        base: usize,
        verify_tap_rows: usize,
    ) -> Option<()> {
        let eg = self.eagle.as_ref()?;
        let h = eg.h;
        let n_em = emitted.len();
        if n_em == 0 || verify_tap_rows < n_em {
            return None;
        }
        let shift = eagle_pos_shift();
        // Resync rows base..base+n_em-1, teacher-forced with the verify's
        // target hiddens (tap rows 0..n_em-1 = h at positions base..):
        // row base+i inputs (token_{base+i}, h_{base+i}).
        let tap_ptr = |li: usize, row: usize| -> u64 {
            eg.tap_decode[li].device_pointer().cu_deviceptr() + (row * h * 4) as u64
        };
        let sources: Vec<[u64; 3]> = (0..n_em)
            .map(|i| [tap_ptr(0, i), tap_ptr(1, i), tap_ptr(2, i)])
            .collect();
        let mut tokens = Vec::with_capacity(n_em);
        tokens.push(prev_last);
        tokens.extend_from_slice(&emitted[..n_em - 1]);
        let positions: Vec<u32> = (0..n_em).map(|i| (base + i + shift) as u32).collect();
        // The draft cycle left the head KV at base+k; rewrite the n_em
        // rows from base (rollback then append overwrites).
        if kv.seq_len() > base {
            kv.rollback(base);
        }
        self.eagle_teacher_rows(eg, &tokens, &sources, &positions, kv, anchor)?;
        self.matmul.stream().synchronize().ok()?;
        Some(())
    }

    /// Head prefill for one target-prefill chunk: the chunk wrote
    /// `chunk_tap_rows` tap rows (target positions pos_base..); head rows
    /// pos_base..pos_base+prompt_after.len()-1 input
    /// (prompt[pos_base+1..], those taps) -- the official shift: head row
    /// p inputs (token_{p+1}, h_p).  The FINAL chunk processes one row
    /// fewer (row L-1 becomes the first draft step, conditioned on the
    /// carry = the chunk's LAST tap row, h_{L-1}).
    pub fn eagle_prefill_chunk(
        &self,
        kv: &mut CutileKvCache,
        prompt_tokens: &[u32],
        pos_base: usize,
        chunk_tap_rows: usize,
        anchor: &Arc<Tensor<f32>>,
    ) -> Option<()> {
        let eg = self.eagle.as_ref()?;
        let m = prompt_tokens.len();
        let rows = eg.tap_rows.get();
        if rows < chunk_tap_rows || chunk_tap_rows == 0 || m > chunk_tap_rows {
            return None;
        }
        let shift = eagle_pos_shift();
        let h = eg.h;
        let tap_ptr = |li: usize, row: usize| -> u64 {
            eg.tap_prefill[li].device_pointer().cu_deviceptr() + (row * h * 4) as u64
        };
        let sources: Vec<[u64; 3]> = (0..m)
            .map(|r| [tap_ptr(0, r), tap_ptr(1, r), tap_ptr(2, r)])
            .collect();
        let positions: Vec<u32> = (0..m).map(|r| (pos_base + r + shift) as u32).collect();
        self.eagle_teacher_rows(eg, prompt_tokens, &sources, &positions, kv, anchor)?;
        self.matmul.stream().synchronize().ok()?;
        Some(())
    }

    /// Resync one head row after a PLAIN decode step: the session's step
    /// was batch row `tap_row` of the last decode forward (taps hold its
    /// hidden at position base-1); head row base-1 inputs (token, that
    /// tap).  Refreshes the carry from the same row.
    pub fn eagle_resync_plain(
        &self,
        kv: &mut CutileKvCache,
        anchor: &Arc<Tensor<f32>>,
        token: u32,
        tap_row: usize,
        base: usize,
    ) -> Option<()> {
        let eg = self.eagle.as_ref()?;
        let rows = eg.tap_rows.get();
        if rows <= tap_row {
            return None;
        }
        let shift = eagle_pos_shift();
        let h = eg.h;
        let tap_ptr = |li: usize| -> u64 {
            eg.tap_decode[li].device_pointer().cu_deviceptr() + (tap_row * h * 4) as u64
        };
        let sources: Vec<[u64; 3]> = vec![[tap_ptr(0), tap_ptr(1), tap_ptr(2)]];
        // Head row base: input (token at position base, h at base) -- the
        // plain step's tap row holds exactly that hidden.
        if kv.seq_len() > base {
            kv.rollback(base);
        }
        self.eagle_teacher_rows(
            eg,
            &[token],
            &sources,
            &[(base + shift) as u32],
            kv,
            anchor,
        )?;
        self.matmul.stream().synchronize().ok()?;
        Some(())
    }
}

/// The speculators training code runs the head with `1 + arange`
/// positions (a uniform +1 vs the official cnets `arange`); the RedHat
/// checkpoint was trained with the speculators stack, so the absolute
/// RoPE phases may be shifted.  Bisect knob (default 1 = speculators
/// convention).
fn eagle_pos_shift() -> usize {
    std::env::var("TEMPURA_EAGLE_POS_SHIFT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
}

/// Rank-2 reshape helpers (the head's staging buffers are rank-1; the
/// GEMV dispatchers take [1, stride] / [m, stride] operands).
fn fc_r2_helper(t: &Arc<Tensor<f32>>, m: usize, k: usize) -> Arc<Tensor<f32>> {
    t.clone()
        .reshape(&[m, k])
        .expect("eagle fc rank-2 reshape")
        .into()
}

