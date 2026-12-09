use crate::{KernelError, Result, RoPE, VerificationTier};
use cuda_core::{Device, Stream};
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel, ToHostVec};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use std::sync::Arc;

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// Core RoPE rotation kernel.
    ///
    /// Each program instance handles one (seq x head) pair, represented by
    /// `pid = program_id(0)`.  The input is pre-split into first and second
    /// halves on the host so the kernel receives two separate 1D tensors.
    /// Cosine and sine values are also pre-expanded per (seq x head) pair
    /// by the host, enabling a single unified kernel for both on-the-fly and
    /// table-based variants.
    ///
    /// Rotation:
    ///   out_first[d]  =  x_first[d] * cos[d] - x_second[d] * sin[d]
    ///   out_second[d] =  x_first[d] * sin[d] + x_second[d] * cos[d]
    ///
    /// All inputs are flattened to `[num_sh * HALF_DIM]`; each program loads
    /// its tile at `[pid]` in the partition grid.
    #[cutile::entry()]
    pub fn cutile_rope_kernel<const HALF_DIM: i32>(
        out_first: &mut Tensor<f32, { [HALF_DIM] }>,
        out_second: &mut Tensor<f32, { [HALF_DIM] }>,
        x_first: &Tensor<f32, { [-1] }>,
        x_second: &Tensor<f32, { [-1] }>,
        cos_table: &Tensor<f32, { [-1] }>,
        sin_table: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let tile_x0 = x_first.partition(shape![HALF_DIM]).load([pid]);
        let tile_x1 = x_second.partition(shape![HALF_DIM]).load([pid]);
        let tile_cos = cos_table.partition(shape![HALF_DIM]).load([pid]);
        let tile_sin = sin_table.partition(shape![HALF_DIM]).load([pid]);
        out_first.store(tile_x0 * tile_cos - tile_x1 * tile_sin);
        out_second.store(tile_x0 * tile_sin + tile_x1 * tile_cos);
    }

    /// Table-based RoPE rotation kernel for decode (seq_len=1).
    ///
    /// All heads share the same sequence position `pos`, which is passed as a
    /// runtime `i32`.  The kernel reads directly from the pre-computed GPU table
    /// `cos_table[pos * HALF_DIM .. (pos+1) * HALF_DIM]` -- no H2D upload needed.
    ///
    /// Grid: (n_heads, 1, 1) -- one program per head.
    ///
    /// Rotation:
    ///   out_first[d]  =  x_first[d] * cos_table[pos, d] - x_second[d] * sin_table[pos, d]
    ///   out_second[d] =  x_first[d] * sin_table[pos, d] + x_second[d] * cos_table[pos, d]
    #[cutile::entry()]
    pub fn cutile_rope_from_table<const HALF_DIM: i32>(
        out_first: &mut Tensor<f32, { [HALF_DIM] }>,
        out_second: &mut Tensor<f32, { [HALF_DIM] }>,
        x_first: &Tensor<f32, { [-1] }>,
        x_second: &Tensor<f32, { [-1] }>,
        cos_table: &Tensor<f32, { [-1] }>,
        sin_table: &Tensor<f32, { [-1] }>,
        pos: i32,
    ) {
        let pid = program_id(0);
        let tile_x0 = x_first.partition(shape![HALF_DIM]).load([pid]);
        let tile_x1 = x_second.partition(shape![HALF_DIM]).load([pid]);
        let tile_cos = cos_table.partition(shape![HALF_DIM]).load([pos]);
        let tile_sin = sin_table.partition(shape![HALF_DIM]).load([pos]);
        out_first.store(tile_x0 * tile_cos - tile_x1 * tile_sin);
        out_second.store(tile_x0 * tile_sin + tile_x1 * tile_cos);
    }

    /// Fused RoPE-on-interleaved kernel: reads the interleaved
    /// [num_sh * head_dim] tensor, applies the rotation, writes the
    /// interleaved result -- replacing the deinterleave -> rope ->
    /// interleave 3-kernel chain (which costs 6 memory round-trips and 3
    /// kernel launches per Q/K per layer; nsys showed ~15us/layer of
    /// prefill time on the chain, 2026-10-29).
    ///
    /// Launches 2*num_sh programs (same grid as `cutile_interleave`):
    /// program `2*sh` writes the rotated FIRST half of head `sh`,
    /// program `2*sh+1` writes the rotated SECOND half. Both programs for
    /// the same `sh` load both halves (L1/L2 absorbs the duplicate read)
    /// and compute the full rotation -- the extra FLOPs are negligible
    /// next to the eliminated round-trips.
    ///
    /// cos/sin tables are PRE-BROADCAST to [num_sh * HALF_DIM] (same
    /// layout the rope_kernel uses): element `sh*HALF_DIM + d` holds the
    /// rotation for (seq_pos = sh/n_heads, dim = d).
    ///
    /// Bitwise-equal to the 3-kernel chain (same indexed loads, same
    /// rotation formula, same store positions).
    #[cutile::entry()]
    pub fn cutile_rope_interleaved<const HALF_DIM: i32>(
        z: &mut Tensor<f32, { [HALF_DIM] }>,
        x: &Tensor<f32, { [-1] }>,
        cos_table: &Tensor<f32, { [-1] }>,
        sin_table: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let sh = pid / 2;
        let half_idx = pid % 2;
        // Load both halves of head sh (deinterleave-style indexed loads).
        let tile_x0 = x.partition(shape![HALF_DIM]).load([2 * sh]);
        let tile_x1 = x.partition(shape![HALF_DIM]).load([2 * sh + 1]);
        // Load cos/sin for this (seq, head) pair.
        let tile_cos = cos_table.partition(shape![HALF_DIM]).load([sh]);
        let tile_sin = sin_table.partition(shape![HALF_DIM]).load([sh]);
        // Rotate (identical formula to cutile_rope_kernel).
        let out0 = tile_x0 * tile_cos - tile_x1 * tile_sin;
        let out1 = tile_x0 * tile_sin + tile_x1 * tile_cos;
        // Store interleaved: even programs write the first half of head sh
        // (position 2*sh), odd programs write the second half (2*sh+1).
        if half_idx == 0 {
            z.store(out0);
        } else {
            z.store(out1);
        }
    }

    /// Non-power-of-two head dims (Phi-3.5: head_dim 96, half 48): cutile
    /// tile dims must be powers of two, so cutile_rope_interleaved's
    /// [HALF_DIM] partition cannot run. This variant tiles the flat
    /// [num_sh * head_dim] tensor into B-element tiles (B = the largest
    /// pow2 divisor of half) with TPH = head_dim / B tiles per head:
    /// program pid handles flat tile pid -- head sh = pid / TPH,
    /// within-head tile j = pid % TPH, second half when j >= TPH/2.
    /// The rotation pair of tile pid is pid -/+ TPH/2. Same rotation
    /// formula and store positions as cutile_rope_interleaved -- the
    /// outputs are element-for-element identical, only the tiling of the
    /// program grid changes.
    #[cutile::entry()]
    pub fn cutile_rope_interleaved_tiled<const B: i32, const TPH: i32>(
        z: &mut Tensor<f32, { [B] }>,
        x: &Tensor<f32, { [-1] }>,
        cos_table: &Tensor<f32, { [-1] }>,
        sin_table: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let ht = TPH / 2;
        let sh = pid / TPH;
        let j = pid % TPH;
        let second = j >= ht;
        let jj = j % ht;
        let pair0 = if second { pid - ht } else { pid };
        let pair1 = if second { pid } else { pid + ht };
        let tile_x0 = x.partition(shape![B]).load([pair0]);
        let tile_x1 = x.partition(shape![B]).load([pair1]);
        let cs_idx = sh * ht + jj;
        let tile_cos = cos_table.partition(shape![B]).load([cs_idx]);
        let tile_sin = sin_table.partition(shape![B]).load([cs_idx]);
        if second {
            z.store(tile_x0 * tile_sin + tile_x1 * tile_cos);
        } else {
            z.store(tile_x0 * tile_cos - tile_x1 * tile_sin);
        }
    }

    /// Batched per-row table rotation for ragged batch decode (m requests,
    /// one position each): ONE launch rotates every request's Q (or K).
    ///
    /// Grid: 2 * m * N_HEADS programs, pid decomposed as
    ///   r = pid / (2 * N_HEADS), h = (pid % (2 * N_HEADS)) / 2,
    ///   half_idx = pid % 2
    /// -- the cutile_rope_interleaved program layout with the (seq, head)
    /// pair drawn from a batch row instead of a prefill sequence slot.
    ///
    /// Differences from cutile_rope_interleaved (neither changes any output
    /// element's value):
    ///   - `x` rows are STRIDED: row r starts at tile `r * SRC_TILES`
    ///     (SRC_TILES = src_stride / HALF_DIM), so the kernel reads the
    ///     projection output directly -- no per-request extraction copies.
    ///   - cos/sin come from `cos_rows`/`sin_rows`, flat `[m * HALF_DIM]`
    ///     per-row gathered table rows (tile index `r`), refreshed per step
    ///     by the engine via `KvScatterWrite::gather_row_by_device_pos` --
    ///     the same table rows the per-request `cutile_rope_from_table`
    ///     path reads at `pos`, so the rotation is bit-identical per
    ///     element (same tile loads, same `a*c - b*s` / `a*s + b*c`
    ///     expressions, same store positions).
    ///
    /// `z` is the contiguous interleaved output `[m * N_HEADS * 2 *
    /// HALF_DIM]`; program pid stores its tile at pid (the
    /// cutile_rope_interleaved store discipline).
    ///
    /// Power-of-two halves only (the `[HALF_DIM]` partition); callers gate
    /// on `CutileRoPE::tile_geometry(head_dim).is_none()`.
    #[cutile::entry()]
    pub fn cutile_rope_rows_batch<const HALF_DIM: i32, const N_HEADS: i32, const SRC_TILES: i32>(
        z: &mut Tensor<f32, { [HALF_DIM] }>,
        x: &Tensor<f32, { [-1] }>,
        cos_rows: &Tensor<f32, { [-1] }>,
        sin_rows: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let per_row = 2 * N_HEADS;
        let r = pid / per_row;
        let rem = pid % per_row;
        let h = rem / 2;
        let half_idx = rem % 2;
        let base = r * SRC_TILES + 2 * h;
        let tile_x0 = x.partition(shape![HALF_DIM]).load([base]);
        let tile_x1 = x.partition(shape![HALF_DIM]).load([base + 1]);
        let tile_cos = cos_rows.partition(shape![HALF_DIM]).load([r]);
        let tile_sin = sin_rows.partition(shape![HALF_DIM]).load([r]);
        if half_idx == 0 {
            z.store(tile_x0 * tile_cos - tile_x1 * tile_sin);
        } else {
            z.store(tile_x0 * tile_sin + tile_x1 * tile_cos);
        }
    }

    /// PARTIAL split-half rope (qwen35-family IMROPE, the hybrid attention
    /// port): rotates the FIRST `rope_dim` channels of each `head_dim`-wide
    /// head with the split-half pairing (d, d + rope_dim/2) -- the pairing
    /// the CPU path gets by gathering the rope portion into a compact
    /// [m, heads, rope_dim] tensor and running CpuRoPE at head_dim=
    /// rope_dim -- and passes the [rope_dim, head_dim) tail through
    /// UNCHANGED (one kernel replaces the gather/rope/scatter chain).
    ///
    /// Grid: num_sh * TPH programs over [RH]-tiles (RH = rope_dim/2,
    /// TPH = head_dim/RH tiles per head); program pid covers (sh = pid/TPH,
    /// within-head tile j = pid%TPH): j==0 is the pair-first half, j==1 the
    /// pair-second half (rotated against tile j==0), j>=2 the frozen tail
    /// (loaded and stored unchanged). cos/sin tables are [num_sh * RH],
    /// element sh*RH + d holding the (seq_pos = sh/n_heads, dim d) rotation.
    #[cutile::entry()]
    pub fn cutile_rope_interleaved_partial<const RH: i32, const TPH: i32>(
        z: &mut Tensor<f32, { [RH] }>,
        x: &Tensor<f32, { [-1] }>,
        cos_table: &Tensor<f32, { [-1] }>,
        sin_table: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let sh = pid / TPH;
        let j = pid % TPH;
        let xp = x.partition(shape![RH]);
        if j == 0 {
            let tile_x0 = xp.load([pid]);
            let tile_x1 = xp.load([pid + 1]);
            let tile_cos = cos_table.partition(shape![RH]).load([sh]);
            let tile_sin = sin_table.partition(shape![RH]).load([sh]);
            z.store(tile_x0 * tile_cos - tile_x1 * tile_sin);
        } else if j == 1 {
            let tile_x0 = xp.load([pid - 1]);
            let tile_x1 = xp.load([pid]);
            let tile_cos = cos_table.partition(shape![RH]).load([sh]);
            let tile_sin = sin_table.partition(shape![RH]).load([sh]);
            z.store(tile_x0 * tile_sin + tile_x1 * tile_cos);
        } else {
            z.store(xp.load([pid]));
        }
    }

    /// Tiled full-table rotation for the non-graph decode fast path on
    /// non-power-of-two head dims: cos/sin come from the precomputed
    /// [max_pos * half] table (or a caller-gathered ONE-ROW buffer with
    /// pos = 0 -- the CUDA-graph decode path refreshes the row per step
    /// via gather_row_by_device_pos, so the graph stays position-correct
    /// without a host pos scalar), row `pos`.
    #[cutile::entry()]
    pub fn cutile_rope_table_tiled<const B: i32, const TPH: i32>(
        z: &mut Tensor<f32, { [B] }>,
        x: &Tensor<f32, { [-1] }>,
        cos_table: &Tensor<f32, { [-1] }>,
        sin_table: &Tensor<f32, { [-1] }>,
        pos: i32,
    ) {
        let pid = program_id(0);
        let ht = TPH / 2;
        let j = pid % TPH;
        let second = j >= ht;
        let jj = j % ht;
        let pair0 = if second { pid - ht } else { pid };
        let pair1 = if second { pid } else { pid + ht };
        let tile_x0 = x.partition(shape![B]).load([pair0]);
        let tile_x1 = x.partition(shape![B]).load([pair1]);
        let cs_idx = pos * ht + jj;
        let tile_cos = cos_table.partition(shape![B]).load([cs_idx]);
        let tile_sin = sin_table.partition(shape![B]).load([cs_idx]);
        if second {
            z.store(tile_x0 * tile_sin + tile_x1 * tile_cos);
        } else {
            z.store(tile_x0 * tile_cos - tile_x1 * tile_sin);
        }
    }

    /// Deinterleave kernel: split interleaved [num_sh x head_dim] into two half-tensors.
    ///
    /// `x` is a flat [num_sh * head_dim] tensor in interleaved layout:
    ///   x[sh * head_dim .. sh * head_dim + half_dim]       = first  half of head sh
    ///   x[sh * head_dim + half_dim .. (sh+1) * head_dim]   = second half of head sh
    ///
    /// With HALF_DIM-element tiles, head sh occupies tiles 2*sh and 2*sh+1.
    /// Each program (pid = sh) loads both tiles using the indexed load API.
    #[cutile::entry()]
    pub fn cutile_deinterleave<const HALF_DIM: i32>(
        first: &mut Tensor<f32, { [HALF_DIM] }>,
        second: &mut Tensor<f32, { [HALF_DIM] }>,
        x: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        first.store(x.partition(shape![HALF_DIM]).load([2 * pid]));
        second.store(x.partition(shape![HALF_DIM]).load([2 * pid + 1]));
    }

    /// Interleave kernel: merge two half-tensors back into flat [num_sh * head_dim].
    ///
    /// Interleave kernel: merge two half-tensors back into [num_sh x head_dim].
    ///
    /// Launches 2xnum_sh programs -- even programs read from `first`, odd from `second`.
    /// Each program writes to exactly one HALF_DIM-element tile at its sequential
    /// pid position using the normal unindexed `store`. No indexed store needed.
    ///
    /// Note: cuTile 0.4.0 rank-1 mapped partitions require MAP_SHAPE=[1]; multi-tile
    /// maps ([2]) are not supported for rank-1 tensors. The 2xprogram approach avoids
    /// that constraint entirely.
    #[cutile::entry()]
    pub fn cutile_interleave<const HALF_DIM: i32>(
        z: &mut Tensor<f32, { [HALF_DIM] }>,
        first: &Tensor<f32, { [-1] }>,
        second: &Tensor<f32, { [-1] }>,
    ) {
        let pid = program_id(0);
        let sh = pid / 2;
        let half_idx = pid % 2;
        if half_idx == 0 {
            z.store(first.partition(shape![HALF_DIM]).load([sh]));
        } else {
            z.store(second.partition(shape![HALF_DIM]).load([sh]));
        }
    }
}

/// Pre-allocated device buffers for zero-allocation RoPE calls.
///
/// Sized for exactly `cap_num_sh` (sequence x head) pairs with a fixed
/// `head_dim`; the z partition's launch grid is derived from the buffer
/// size, so the invariant `num_sh == cap_num_sh` must hold for every
/// `forward_device_scratch` call -- `ensure_capacity` restores it by
/// reallocating when the request size differs (e.g. prefill chunks).
///
/// x_first/x_second/out_first/out_second are half-dim intermediates that live
/// entirely within one call: the kernel API returns them after use, so they are
/// put back into the pool at the end of each call.
///
/// z is the full-dim output shared with the caller via Arc.  The caller's Arc is
/// dropped at the end of each layer-loop body; the stored Arc's strong_count drops
/// to 1 at that point, allowing `Arc::try_unwrap` to reclaim it at the next call.
///
/// cos_t/sin_t cache the uploaded cos/sin tables for the standard
/// (multi-token) path keyed by (positions, theta): identical across all layer
/// calls within one forward, so the CPU compute + 2 H2D uploads happen once
/// per chunk instead of once per layer.
pub struct RopeScratch {
    pub cap_num_sh: usize,
    pub head_dim: usize,
    x_first: Option<Tensor<f32>>,
    x_second: Option<Tensor<f32>>,
    out_first: Option<Tensor<f32>>,
    out_second: Option<Tensor<f32>>,
    z: Option<Arc<Tensor<f32>>>,
    cs_theta: f32,
    cs_positions: Vec<u32>,
    cos_t: Option<Arc<Tensor<f32>>>,
    sin_t: Option<Arc<Tensor<f32>>>,
}

unsafe impl Send for RopeScratch {}
unsafe impl Sync for RopeScratch {}

impl RopeScratch {
    /// Allocate five device buffers sized for `cap_num_sh` (seq x head) pairs.
    pub fn new(
        stream: &Arc<Stream>,
        cap_num_sh: usize,
        head_dim: usize,
    ) -> std::result::Result<Self, KernelError> {
        let half = head_dim / 2;
        let alloc = |n: usize| -> std::result::Result<Tensor<f32>, KernelError> {
            api::zeros::<f32>(&[n])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))
        };
        Ok(Self {
            cap_num_sh,
            head_dim,
            x_first: Some(alloc(cap_num_sh * half)?),
            x_second: Some(alloc(cap_num_sh * half)?),
            out_first: Some(alloc(cap_num_sh * half)?),
            out_second: Some(alloc(cap_num_sh * half)?),
            z: Some(Arc::new(alloc(cap_num_sh * head_dim)?)),
            cs_theta: 0.0,
            cs_positions: Vec::new(),
            cos_t: None,
            sin_t: None,
        })
    }

    /// Reallocate the five rotation buffers for exactly `num_sh` pairs.
    ///
    /// Called by the multi-token path when the current allocation does not
    /// match (prefill chunks vs the decode-sized initial allocation).  Only
    /// blocking cost is the allocation itself, once per size change -- never
    /// per layer.
    ///
    /// MUST NOT be called on a scratch whose buffers are pointer-baked into a
    /// captured CUDA graph (reallocation invalidates the captured pointers).
    /// The engine keeps separate prefill scratches for this reason; the
    /// decode/graph scratches always call with num_sh == cap_num_sh so this
    /// is a no-op for them.
    pub fn ensure_capacity(
        &mut self,
        num_sh: usize,
        stream: &Arc<Stream>,
    ) -> std::result::Result<(), KernelError> {
        if num_sh == self.cap_num_sh {
            return Ok(());
        }
        let half = self.head_dim / 2;
        let alloc = |n: usize| -> std::result::Result<Tensor<f32>, KernelError> {
            api::zeros::<f32>(&[n])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))
        };
        self.x_first = Some(alloc(num_sh * half)?);
        self.x_second = Some(alloc(num_sh * half)?);
        self.out_first = Some(alloc(num_sh * half)?);
        self.out_second = Some(alloc(num_sh * half)?);
        self.z = Some(Arc::new(alloc(num_sh * self.head_dim)?));
        self.cap_num_sh = num_sh;
        Ok(())
    }
}

/// GPU-accelerated Rotary Position Embeddings using NVIDIA cuTile Rust (`cutile-rs`).
///
/// The host precomputes cosine and sine values per (batch x seq x head) pair
/// so the GPU kernel receives only pre-expanded tables.  This keeps the kernel
/// simple and avoids the need for per-program scalar parameters.
///
/// When `precompute_table` has been called, the full `[max_pos x half_dim]`
/// cos/sin tables live on the GPU.  `forward_device_scratch` uses them for
/// single-token decode steps: no H2D upload at all -- just a position index
/// passed as a runtime `i32` to `cutile_rope_from_table`.
pub struct CutileRoPE {
    device: Arc<Device>,
    stream: Arc<Stream>,
    /// Pre-computed cosine table on GPU: `[max_pos * half_dim]`.
    /// Populated once by `precompute_table`; `None` until then.
    cos_table: Option<Arc<Tensor<f32>>>,
    /// Pre-computed sine table on GPU: `[max_pos * half_dim]`.
    sin_table: Option<Arc<Tensor<f32>>>,
    /// Number of positions in the pre-computed tables (0 when not populated).
    table_max_pos: usize,
    /// Half of the head dimension used when building the tables (0 when not populated).
    table_half_dim: usize,
    /// RoPE mscale (llama.cpp attn_factor / YaRN mscale): multiplies every
    /// cos/sin this struct computes or uploads (Phi longrope: 1.1902). The
    /// CPU reference (kernels/src/rope.rs) applies the same factor.
    mscale: f32,
}

unsafe impl Send for CutileRoPE {}
unsafe impl Sync for CutileRoPE {}

impl CutileRoPE {
    /// Initialise with the default CUDA device (ordinal 0).
    pub fn new() -> Result<Self> {
        Self::with_device(0)
    }

    /// Initialise with a specific CUDA device ordinal.
    pub fn with_device(ordinal: usize) -> Result<Self> {
        let device =
            Arc::new(Device::new(ordinal).map_err(|e| KernelError::InvalidConfig(e.to_string()))?);
        let stream = device
            .primary_context()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .new_stream()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self {
            device,
            stream,
            cos_table: None,
            sin_table: None,
            table_max_pos: 0,
            table_half_dim: 0,
            mscale: 1.0,
        })
    }

    /// Set the RoPE mscale (attn_factor). Must be called before
    /// `precompute_table` so the decode tables carry it.
    pub fn set_mscale(&mut self, mscale: f32) {
        self.mscale = mscale;
    }

    /// Tile geometry for non-power-of-two head dims (Phi-3.5: head_dim 96,
    /// half 48 -- cutile tile dims must be pow2, so the [half]-partitioned
    /// kernels cannot run). Returns `(B, TPH)`: B-element inner tiles
    /// (B = largest pow2 divisor of half) and TPH = head_dim / B tiles per
    /// head. `None` when half is already a power of two (use the existing
    /// kernels) or when no usable B exists (half < 4 -- no real model).
    pub fn tile_geometry(head_dim: usize) -> Option<(usize, usize)> {
        if head_dim % 2 != 0 {
            return None;
        }
        let half = head_dim / 2;
        if half == 0 || half & (half - 1) == 0 {
            return None;
        }
        let b = half & half.wrapping_neg();
        if b < 4 {
            return None;
        }
        Some((b, head_dim / b))
    }

    /// Pre-compute the full RoPE frequency table and upload it to the GPU once.
    ///
    /// After this call, `forward_device_scratch` uses the on-GPU tables for
    /// single-token decode steps -- no H2D cos/sin transfer per token.
    ///
    /// `max_pos` should be `config.max_seq_len.min(4096)`.
    /// `head_dim` must be even.
    pub fn precompute_table(
        &mut self,
        max_pos: usize,
        head_dim: usize,
        theta: f32,
        stream: &Arc<Stream>,
    ) -> Result<()> {
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        let half = head_dim / 2;
        let mut cos_data = vec![0.0f32; max_pos * half];
        let mut sin_data = vec![0.0f32; max_pos * half];
        for pos in 0..max_pos {
            for d in 0..half {
                let freq = pos as f32 / theta.powf(2.0 * d as f32 / head_dim as f32);
                cos_data[pos * half + d] = freq.cos() * self.mscale;
                sin_data[pos * half + d] = freq.sin() * self.mscale;
            }
        }
        let cos_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(cos_data))
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();
        let sin_t: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(sin_data))
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();
        self.cos_table = Some(cos_t);
        self.sin_table = Some(sin_t);
        self.table_max_pos = max_pos;
        self.table_half_dim = half;
        Ok(())
    }

    /// Device pointers and geometry of the precomputed cos/sin tables:
    /// `(cos_ptr, sin_ptr, half_dim, max_pos)`.
    ///
    /// Used by the engine to refresh one-row cos/sin buffers per decode step
    /// via `KvScatterWrite::gather_row_by_device_pos` (position read from
    /// device memory), keeping CUDA-graph RoPE replays position-correct.
    /// Returns `None` when no table has been precomputed.
    pub fn table_ptrs(
        &self,
    ) -> Option<(
        cuda_core::sys::CUdeviceptr,
        cuda_core::sys::CUdeviceptr,
        usize,
        usize,
    )> {
        let cos = self.cos_table.as_ref()?;
        let sin = self.sin_table.as_ref()?;
        Some((
            cos.device_pointer().cu_deviceptr(),
            sin.device_pointer().cu_deviceptr(),
            self.table_half_dim,
            self.table_max_pos,
        ))
    }

    /// Number of positions covered by the precomputed table.
    ///
    /// Decode steps at positions >= this value must not use the graph/table
    /// rope path (the engine routes them to the standard rope path).
    pub fn table_max_pos(&self) -> usize {
        self.table_max_pos
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// Apply rotary embeddings via a pre-built cos/sin table.
    ///
    /// `cos_sin_table` is flat `[max_pos * half * 2]` where
    ///   `table[(pos * half + d) * 2 + 0]` = cos,
    ///   `table[(pos * half + d) * 2 + 1]` = sin.
    pub fn forward_table(
        &self,
        x: &mut [f32],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        cos_sin_table: &[f32],
    ) -> Result<()> {
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        let half = head_dim / 2;
        let num_sh = batch * seq_len * num_heads;
        if x.len() != num_sh * head_dim {
            return Err(KernelError::DimensionMismatch {
                expected: num_sh * head_dim,
                got: x.len(),
            });
        }

        // Pre-expand cos/sin: [num_sh, half] -- replicate same position across all heads.
        let mut cos_exp = vec![0.0f32; num_sh * half];
        let mut sin_exp = vec![0.0f32; num_sh * half];
        for b in 0..batch {
            for s in 0..seq_len {
                let pos = positions[b * seq_len + s] as usize;
                for h in 0..num_heads {
                    let sh = (b * seq_len + s) * num_heads + h;
                    for d in 0..half {
                        let ti = (pos * half + d) * 2;
                        cos_exp[sh * half + d] = cos_sin_table[ti];
                        sin_exp[sh * half + d] = cos_sin_table[ti + 1];
                    }
                }
            }
        }

        self.apply_rotation(x, num_sh, head_dim, half, cos_exp, sin_exp)
    }
}

impl RoPE for CutileRoPE {
    fn verification_tier(&self) -> VerificationTier {
        VerificationTier::Tested
    }

    /// Apply rotary position embeddings in-place (on-the-fly frequency computation).
    ///
    /// `x` must have length `batch * seq_len * num_heads * head_dim`.
    /// Frequencies are computed on the host as `cos/sin(pos / theta^(2d/head_dim))`
    /// then uploaded as pre-expanded tables for the GPU kernel.
    fn forward(
        &self,
        x: &mut [f32],
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        theta: f32,
        _attn_factor: f32,
    ) -> Result<()> {
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        let half = head_dim / 2;
        let num_sh = batch * seq_len * num_heads;
        if x.len() != num_sh * head_dim {
            return Err(KernelError::DimensionMismatch {
                expected: num_sh * head_dim,
                got: x.len(),
            });
        }

        // Pre-expand cos/sin: compute on host, then pass to kernel.
        let mut cos_exp = vec![0.0f32; num_sh * half];
        let mut sin_exp = vec![0.0f32; num_sh * half];
        for b in 0..batch {
            for s in 0..seq_len {
                let pos = positions[b * seq_len + s] as f32;
                for h in 0..num_heads {
                    let sh = (b * seq_len + s) * num_heads + h;
                    for d in 0..half {
                        let freq = pos / theta.powf(2.0 * d as f32 / head_dim as f32);
                        cos_exp[sh * half + d] = freq.cos();
                        sin_exp[sh * half + d] = freq.sin();
                    }
                }
            }
        }

        self.apply_rotation(x, num_sh, head_dim, half, cos_exp, sin_exp)
    }
}

impl CutileRoPE {
    /// Apply RoPE entirely on device: deinterleave x on the GPU, rotate, and
    /// return a rotated device tensor -- no download of `x_dev` required.
    ///
    /// The only host-to-device transfers are the cos/sin tables, which are
    /// `seq_len x n_heads x head_dim/2` floats -- tiny even for large batches.
    /// The rotation itself runs on the GPU via the existing split-half kernel.
    /// Output halves are downloaded and reconstructed on the CPU before a
    /// final upload; this intermediate step will be eliminated once cutile
    /// supports indexed device-side stores.
    ///
    /// PCIe transfers per call: 2 H->D (cos/sin) + 2 D->H (output halves) + 1 H->D (result)
    /// vs. the host-side path: 1 D->H (download x) + 4 H->D + 2 D->H + 1 H->D = 8 transfers.
    ///
    /// The `stream` parameter is the shared CUDA stream from the caller (typically the
    /// matmul stream), which avoids cross-stream synchronization overhead.
    pub fn forward_device(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        positions: &[u32],
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        let half = head_dim / 2;
        let num_sh = seq_len * n_heads;

        // -- 1. Compute cos/sin tables on CPU -- tiny: num_sh * half floats each --
        let mut cos_exp = vec![0.0f32; num_sh * half];
        let mut sin_exp = vec![0.0f32; num_sh * half];
        for s in 0..seq_len {
            let pos = positions[s] as f32;
            for h in 0..n_heads {
                let sh = s * n_heads + h;
                for d in 0..half {
                    let freq = pos / theta.powf(2.0 * d as f32 / head_dim as f32);
                    cos_exp[sh * half + d] = freq.cos() * self.mscale;
                    sin_exp[sh * half + d] = freq.sin() * self.mscale;
                }
            }
        }

        let upload_vec = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>> {
            Ok(api::copy_host_vec_to_device(&Arc::new(v))
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into())
        };

        // -- 2. Upload cos/sin to device (2 H->D, tiny) -------------------------
        let cos_t = upload_vec(cos_exp)?;
        let sin_t = upload_vec(sin_exp)?;

        // -- Non-pow2 head dims: ONE tiled fused kernel (the [half]-partitioned
        // chain below cannot run -- cutile tiles must be powers of two).
        if let Some((b, tph)) = Self::tile_geometry(head_dim) {
            let z_alloc = api::zeros::<f32>(&[num_sh * head_dim])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            let z_part = z_alloc.partition([b]);
            let (z_t, _x, _c, _s) = unsafe {
                kernels::cutile_rope_interleaved_tiled(z_part, x_dev.clone(), cos_t, sin_t)
                    .generics(vec![b.to_string(), tph.to_string()])
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
            unsafe {
                stream
                    .synchronize()
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            }
            return Ok(Arc::new(z_t.unpartition()));
        }

        // -- 3-5. Deinterleave -> RoPE -> Interleave: all async, one final sync --
        // Allocations (api::zeros) block only for cudaMalloc (fast); the kernel
        // launches that fill them use async_on so no CPU sync between them.
        // A single stream.synchronize() at the end covers all three kernels.
        let x_first_t = api::zeros::<f32>(&[num_sh * half])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([half]);
        let x_second_t = api::zeros::<f32>(&[num_sh * half])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([half]);

        let generics = vec![half.to_string()];

        // SAFETY: tensors are read/written only after the final stream.synchronize().
        let (x_first_dev, x_second_dev, _x) = unsafe {
            kernels::cutile_deinterleave(x_first_t, x_second_t, x_dev.clone())
                .generics(generics.clone())
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        let x_first_arc: Arc<Tensor<f32>> = Arc::new(x_first_dev.unpartition());
        let x_second_arc: Arc<Tensor<f32>> = Arc::new(x_second_dev.unpartition());

        let out_first_t = api::zeros::<f32>(&[num_sh * half])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([half]);
        let out_second_t = api::zeros::<f32>(&[num_sh * half])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([half]);

        let (out_f, out_s, _xf, _xs, _c, _s) = unsafe {
            kernels::cutile_rope_kernel(
                out_first_t,
                out_second_t,
                x_first_arc,
                x_second_arc,
                cos_t,
                sin_t,
            )
            .generics(generics)
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        let first_arc: Arc<Tensor<f32>> = Arc::new(out_f.unpartition());
        let second_arc: Arc<Tensor<f32>> = Arc::new(out_s.unpartition());

        // 2xnum_sh programs, each writes one HALF_DIM tile (even->first, odd->second).
        let z_t_alloc = api::zeros::<f32>(&[num_sh * head_dim])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([half]);

        let (z_t, _of, _os) = unsafe {
            kernels::cutile_interleave(z_t_alloc, first_arc, second_arc)
                .generics(vec![half.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        // Single sync covers deinterleave + rope + interleave.
        // SAFETY: synchronize waits for all stream ops; no concurrent access.
        unsafe {
            stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        }

        Ok(Arc::new(z_t.unpartition()))
    }

    /// Host-side cos/sin tables for [`Self::forward_device_scratch_partial_persistent`]:
    /// the EXACT formula of `forward_device_scratch_partial`'s cache-miss path
    /// (the wrapper refreshes persistent device tensors with this content
    /// before each CUDA-graph replay -- bit-identical to the eager upload).
    pub fn partial_cos_sin_host(
        &self,
        position: u32,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        theta: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let rh = rope_dim / 2;
        let num_sh = n_heads;
        let mut freqs = vec![0.0f32; rh];
        let pos = position as f32;
        for d in 0..rh {
            freqs[d] = pos / theta.powf(2.0 * d as f32 / rope_dim as f32);
        }
        let mut cos_exp = vec![0.0f32; num_sh * rh];
        let mut sin_exp = vec![0.0f32; num_sh * rh];
        for h in 0..n_heads {
            for d in 0..rh {
                let f = freqs[d];
                cos_exp[h * rh + d] = f.cos() * self.mscale;
                sin_exp[h * rh + d] = f.sin() * self.mscale;
            }
        }
        (cos_exp, sin_exp)
    }

    /// [`Self::forward_device_scratch_partial`] with CALLER-PROVIDED
    /// persistent cos/sin tables (CUDA-graph capture: the eager path
    /// allocates + uploads fresh tables per position, which is illegal
    /// inside capture and address-unstable across steps; the wrapper
    /// refreshes the persistent tensors' CONTENT before each replay).
    /// Same kernel, same generics, same z scratch -- bit-identical to the
    /// eager cache-hit path given equal table content.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_device_scratch_partial_persistent(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        cos_t: Arc<Tensor<f32>>,
        sin_t: Arc<Tensor<f32>>,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        scratch: &mut RopeScratch,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let num_sh = seq_len * n_heads;
        if scratch.head_dim != head_dim {
            return Err(KernelError::InvalidConfig(format!(
                "forward_device_scratch_partial_persistent: scratch head_dim {} != {head_dim}",
                scratch.head_dim
            )));
        }
        if rope_dim % 2 != 0 || head_dim % rope_dim != 0 || !rope_dim.is_power_of_two() {
            return Err(KernelError::InvalidConfig(format!(
                "partial rope: rope_dim {rope_dim} must be an even power of two dividing \
                 head_dim {head_dim}"
            )));
        }
        let rh = rope_dim / 2;
        let tph = head_dim / rh;
        scratch.ensure_capacity(num_sh, stream)?;

        let z_tensor = scratch
            .z
            .take()
            .and_then(|arc| Arc::try_unwrap(arc).ok())
            .unwrap_or_else(|| {
                api::zeros::<f32>(&[scratch.cap_num_sh * scratch.head_dim])
                    .sync_on(stream)
                    .expect("RopeScratch: z fallback alloc failed")
            });
        let (z_t, _x, _c, _s) = unsafe {
            kernels::cutile_rope_interleaved_partial(
                z_tensor.partition([rh]),
                x_dev.clone(),
                cos_t,
                sin_t,
            )
            .generics(vec![rh.to_string(), tph.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        let z_arc = Arc::new(z_t.unpartition());
        scratch.z = Some(z_arc.clone());
        Ok(z_arc)
    }

    /// Apply RoPE on device, reusing pre-allocated scratch buffers.
    ///
    /// Falls back to the allocating `forward_device` path when `seq_len * n_heads`
    /// exceeds `scratch.cap_num_sh` or `head_dim` does not match.
    ///
    /// Intermediate buffers (x_first/x_second/out_first/out_second) are reclaimed
    /// from the cuTile kernel return values after each call.  The z output buffer is
    /// shared with the caller via Arc: the caller's copy is dropped at the end of
    /// the layer loop body, leaving scratch.z as the sole owner, which allows
    /// `Arc::try_unwrap` to reclaim it at the start of the next call.
    ///
    /// The `stream` parameter is the shared CUDA stream from the caller (typically the
    /// matmul stream), which avoids cross-stream synchronization overhead.
    pub fn forward_device_scratch(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        positions: &[u32],
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
        scratch: &mut RopeScratch,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let num_sh = seq_len * n_heads;
        if head_dim != scratch.head_dim {
            return self
                .forward_device(x_dev, positions, seq_len, n_heads, head_dim, theta, stream);
        }
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        let half = head_dim / 2;

        // Grow/shrink the rotation buffers to exactly num_sh (prefill chunks
        // vs the decode-sized initial allocation).  No-op for decode callers
        // (num_sh == cap).  See RopeScratch::ensure_capacity for the
        // graph-safety contract.
        scratch.ensure_capacity(num_sh, stream)?;

        // -- Fast decode path: read cos/sin from pre-computed GPU table ----------
        // Requires seq_len=1 (all heads share the same position) and a populated
        // table covering the requested position.  No H2D upload at all.
        if seq_len == 1 {
            if let (Some(cos_t), Some(sin_t)) = (&self.cos_table, &self.sin_table) {
                if self.table_half_dim == half {
                    let pos = positions[0] as usize;
                    if pos < self.table_max_pos {
                        return self.forward_device_scratch_from_table(
                            x_dev, pos as i32, n_heads, head_dim, half, cos_t, sin_t, scratch,
                            stream,
                        );
                    }
                }
            }
        }

        // -- Standard path: compute cos/sin on CPU, upload H2D -----------------
        // Cache hit (same positions + theta, e.g. layers 2..N of the same
        // prefill chunk): zero host math, zero H2D.  The per-(s,d) frequency
        // is computed once and replicated across heads (the old loop recomputed
        // powf/cos/sin per head -- num_sh*half transcendentals per layer).
        let cs_hit = scratch.cs_theta == theta
            && scratch.cs_positions.as_slice() == positions
            && scratch.cos_t.is_some()
            && scratch.sin_t.is_some();
        let (cos_t, sin_t) = if cs_hit {
            (
                scratch.cos_t.clone().unwrap(),
                scratch.sin_t.clone().unwrap(),
            )
        } else {
            let mut freqs = vec![0.0f32; seq_len * half];
            for s in 0..seq_len {
                let pos = positions[s] as f32;
                for d in 0..half {
                    freqs[s * half + d] = pos / theta.powf(2.0 * d as f32 / head_dim as f32);
                }
            }
            let mut cos_exp = vec![0.0f32; num_sh * half];
            let mut sin_exp = vec![0.0f32; num_sh * half];
            for s in 0..seq_len {
                for h in 0..n_heads {
                    let sh = s * n_heads + h;
                    for d in 0..half {
                        let f = freqs[s * half + d];
                        cos_exp[sh * half + d] = f.cos() * self.mscale;
                        sin_exp[sh * half + d] = f.sin() * self.mscale;
                    }
                }
            }

            let upload_vec = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>> {
                Ok(api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    .into())
            };

            let cos_t = upload_vec(cos_exp)?;
            let sin_t = upload_vec(sin_exp)?;
            scratch.cs_theta = theta;
            scratch.cs_positions = positions.to_vec();
            (cos_t, sin_t)
        };

        // -- Fused single-kernel path (default) --------------------------------
        // ONE kernel replaces the deinterleave -> rope -> interleave chain:
        // reads the interleaved input, applies the rotation, writes the
        // interleaved output (bitwise-equal; eliminates 4 memory
        // round-trips and 2 kernel launches per Q/K per layer).
        // TEMPURA_NO_FUSED_ROPE=1 bisects back to the 3-kernel chain (pow2
        // halves only -- non-pow2 always takes the fused tiled kernel).
        if std::env::var("TEMPURA_NO_FUSED_ROPE").as_deref() != Ok("1")
            || Self::tile_geometry(head_dim).is_some()
        {
            let x_flat = x_dev.clone();

            let z_tensor = scratch
                .z
                .take()
                .and_then(|arc| Arc::try_unwrap(arc).ok())
                .unwrap_or_else(|| {
                    api::zeros::<f32>(&[scratch.cap_num_sh * scratch.head_dim])
                        .sync_on(stream)
                        .expect("RopeScratch: z fallback alloc failed")
                });

            // Non-pow2 head dims: the tiled fused kernel (same rotation,
            // B-element tiles; the [half] partition cannot run).
            let (z_t, c_ret, s_ret) = if let Some((b, tph)) = Self::tile_geometry(head_dim) {
                let (z_t, _x, c_ret, s_ret) = unsafe {
                    kernels::cutile_rope_interleaved_tiled(
                        z_tensor.partition([b]),
                        x_flat,
                        cos_t,
                        sin_t,
                    )
                    .generics(vec![b.to_string(), tph.to_string()])
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                };
                (z_t, c_ret, s_ret)
            } else {
                let (z_t, _x, c_ret, s_ret) = unsafe {
                    kernels::cutile_rope_interleaved(
                        z_tensor.partition([half]),
                        x_flat,
                        cos_t,
                        sin_t,
                    )
                    .generics(vec![half.to_string()])
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                };
                (z_t, c_ret, s_ret)
            };

            if !cs_hit {
                scratch.cos_t = Some(c_ret);
                scratch.sin_t = Some(s_ret);
            }

            let z_arc = Arc::new(z_t.unpartition());
            scratch.z = Some(z_arc.clone());
            return Ok(z_arc);
        }

        // -- 3-kernel chain (TEMPURA_NO_FUSED_ROPE=1 bisect path; pow2 halves
        // only -- non-pow2 always takes the fused tiled kernel above) --------
        // x_dev is already rank-1 (1 stride) because all GEMV paths now call
        // unpartition().reshape(&[n]) before returning, which collapses the
        // partition-stride metadata that partition([1]).unpartition() used to leave
        // behind.  Pass x_dev directly -- no host round-trip needed.
        let x_flat = x_dev.clone();

        let generics = vec![half.to_string()];

        // Reclaim the z output buffer from the previous call.  In single-threaded
        // inference the caller's Arc is always dropped before this point, so
        // try_unwrap succeeds.  On a miss (first call or unexpected extra ref),
        // allocate fresh without blocking the common path.
        let z_tensor = scratch
            .z
            .take()
            .and_then(|arc| Arc::try_unwrap(arc).ok())
            .unwrap_or_else(|| {
                api::zeros::<f32>(&[scratch.cap_num_sh * scratch.head_dim])
                    .sync_on(stream)
                    .expect("RopeScratch: z fallback alloc failed")
            });

        // With rope_cap=1 the scratch is sized for exactly one decode step:
        // cap_num_sh = n_heads and num_sh = seq_len*n_heads = n_heads. They are equal
        // so the scratch tensors already have exactly the right number of elements.
        let x_first_flat = scratch.x_first.take().expect("RopeScratch x_first missing");
        let x_second_flat = scratch
            .x_second
            .take()
            .expect("RopeScratch x_second missing");
        let out_first_flat = scratch
            .out_first
            .take()
            .expect("RopeScratch out_first missing");
        let out_second_flat = scratch
            .out_second
            .take()
            .expect("RopeScratch out_second missing");

        // SAFETY: tensors are read/written only after the final stream.synchronize().
        let (x_first_dev, x_second_dev, _x) = unsafe {
            kernels::cutile_deinterleave(
                x_first_flat.partition([half]),
                x_second_flat.partition([half]),
                x_flat,
            )
            .generics(generics.clone())
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        // x_first_arc / x_second_arc are moved into rope_kernel; the kernel
        // returns them in the xf_ret / xs_ret slots so we can reclaim them.
        let x_first_arc: Arc<Tensor<f32>> = Arc::new(x_first_dev.unpartition());
        let x_second_arc: Arc<Tensor<f32>> = Arc::new(x_second_dev.unpartition());

        let (out_f, out_s, xf_ret, xs_ret, c_ret, s_ret) = unsafe {
            kernels::cutile_rope_kernel(
                out_first_flat.partition([half]),
                out_second_flat.partition([half]),
                x_first_arc,
                x_second_arc,
                cos_t,
                sin_t,
            )
            .generics(generics)
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        // first_arc / second_arc are moved into interleave; returned as of_ret / os_ret.
        let first_arc: Arc<Tensor<f32>> = Arc::new(out_f.unpartition());
        let second_arc: Arc<Tensor<f32>> = Arc::new(out_s.unpartition());

        let z_tensor_part = z_tensor.partition([half]);

        let (z_t, of_ret, os_ret) = unsafe {
            kernels::cutile_interleave(z_tensor_part, first_arc, second_arc)
                .generics(vec![half.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        // All kernels (deinterleave + rope + interleave) are queued async on the
        // stream.  GPU-side consumers execute in order; caller syncs before CPU read.
        scratch.x_first = Some(Arc::try_unwrap(xf_ret).expect("xf_ret not unique"));
        scratch.x_second = Some(Arc::try_unwrap(xs_ret).expect("xs_ret not unique"));
        scratch.out_first = Some(Arc::try_unwrap(of_ret).expect("of_ret not unique"));
        scratch.out_second = Some(Arc::try_unwrap(os_ret).expect("os_ret not unique"));
        // On a cache miss the freshly uploaded tables enter the cache via the
        // kernel returns; on a hit the returns are clones of what is already
        // cached and simply drop.
        if !cs_hit {
            scratch.cos_t = Some(c_ret);
            scratch.sin_t = Some(s_ret);
        }

        let z_arc = Arc::new(z_t.unpartition());
        scratch.z = Some(z_arc.clone());
        Ok(z_arc)
    }

    /// Gemma-4 RoPE with a pair-count freeze: identical to
    /// [`Self::forward_device_scratch`] except the cos/sin tables hold the
    /// identity (freq 0 -> cos 1, sin 0) for every pair `d >= freeze_pairs`
    /// -- the ggml rope_freqs 1e30-factor freeze, expressed as a pair-count
    /// cutoff (Gemma-4 full-attention layers: partial NEOX over the first
    /// `rot_pairs_full` pairs of the head_dim/2 split-half pairing).
    ///
    /// SCRATCH CONSTRAINT: the cos/sin cache is keyed by (theta, positions)
    /// only -- a scratch used here with a given theta must never be reused
    /// by another freeze value at the same theta (the Gemma-4 forward keeps
    /// one scratch per layer class: SWA theta 10000 unfrozen, full theta
    /// 1e6 frozen at rot_pairs).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_device_scratch_freeze(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        positions: &[u32],
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
        freeze_pairs: usize,
        scratch: &mut RopeScratch,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let num_sh = seq_len * n_heads;
        if scratch.head_dim != head_dim {
            return Err(KernelError::InvalidConfig(format!(
                "forward_device_scratch_freeze: scratch head_dim {} != {head_dim} \
                 (keep one scratch per Gemma-4 layer class)",
                scratch.head_dim
            )));
        }
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        let half = head_dim / 2;
        let freeze = freeze_pairs.min(half);

        scratch.ensure_capacity(num_sh, stream)?;

        // cos/sin cache -- same contract as forward_device_scratch (the
        // freeze is folded into the freq table, constant per scratch user).
        let cs_hit = scratch.cs_theta == theta
            && scratch.cs_positions.as_slice() == positions
            && scratch.cos_t.is_some()
            && scratch.sin_t.is_some();
        let (cos_t, sin_t) = if cs_hit {
            (
                scratch.cos_t.clone().unwrap(),
                scratch.sin_t.clone().unwrap(),
            )
        } else {
            let mut freqs = vec![0.0f32; seq_len * half];
            for s in 0..seq_len {
                let pos = positions[s] as f32;
                for d in 0..half {
                    // Frozen tail: freq 0 -> cos 1, sin 0 (identity pair).
                    freqs[s * half + d] = if d < freeze {
                        pos / theta.powf(2.0 * d as f32 / head_dim as f32)
                    } else {
                        0.0
                    };
                }
            }
            let mut cos_exp = vec![0.0f32; num_sh * half];
            let mut sin_exp = vec![0.0f32; num_sh * half];
            for s in 0..seq_len {
                for h in 0..n_heads {
                    let sh = s * n_heads + h;
                    for d in 0..half {
                        let f = freqs[s * half + d];
                        cos_exp[sh * half + d] = f.cos() * self.mscale;
                        sin_exp[sh * half + d] = f.sin() * self.mscale;
                    }
                }
            }
            let upload_vec = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>> {
                Ok(api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    .into())
            };
            let cos_t = upload_vec(cos_exp)?;
            let sin_t = upload_vec(sin_exp)?;
            scratch.cs_theta = theta;
            scratch.cs_positions = positions.to_vec();
            (cos_t, sin_t)
        };

        // Fused interleaved kernel (the standard path's default; the
        // identity pairs load/store unchanged through it).
        let z_tensor = scratch
            .z
            .take()
            .and_then(|arc| Arc::try_unwrap(arc).ok())
            .unwrap_or_else(|| {
                api::zeros::<f32>(&[scratch.cap_num_sh * scratch.head_dim])
                    .sync_on(stream)
                    .expect("RopeScratch: z fallback alloc failed")
            });
        let z_arc = if let Some((b, tph)) = Self::tile_geometry(head_dim) {
            let (z_t, _x, c_ret, s_ret) = unsafe {
                kernels::cutile_rope_interleaved_tiled(
                    z_tensor.partition([b]),
                    x_dev.clone(),
                    cos_t,
                    sin_t,
                )
                .generics(vec![b.to_string(), tph.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
            if !cs_hit {
                scratch.cos_t = Some(c_ret);
                scratch.sin_t = Some(s_ret);
            }
            Arc::new(z_t.unpartition())
        } else {
            let (z_t, _x, c_ret, s_ret) = unsafe {
                kernels::cutile_rope_interleaved(
                    z_tensor.partition([half]),
                    x_dev.clone(),
                    cos_t,
                    sin_t,
                )
                .generics(vec![half.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
            if !cs_hit {
                scratch.cos_t = Some(c_ret);
                scratch.sin_t = Some(s_ret);
            }
            Arc::new(z_t.unpartition())
        };
        scratch.z = Some(z_arc.clone());
        Ok(z_arc)
    }

    /// PARTIAL split-half rope over the first `rope_dim` channels of each
    /// `head_dim`-wide head (qwen35-family IMROPE): the exact CPU-semantics
    /// pairing (d, d + rope_dim/2) computed from theta with the ROPE_DIM
    /// denominator, tail channels passed through unchanged.  The cos/sin
    /// tables are [num_sh * rope_dim/2] -- NARROWER than the full-width
    /// methods' [num_sh * head_dim/2]: a scratch used here must never be
    /// reused by a full-width caller at the same theta (keep one dedicated
    /// partial scratch per tensor class, the freeze-scratch rule).
    ///
    /// Power-of-two rope halves only (the [RH] partition); head_dim must be
    /// a multiple of rope_dim.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_device_scratch_partial(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        positions: &[u32],
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        theta: f32,
        scratch: &mut RopeScratch,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let num_sh = seq_len * n_heads;
        if scratch.head_dim != head_dim {
            return Err(KernelError::InvalidConfig(format!(
                "forward_device_scratch_partial: scratch head_dim {} != {head_dim} \
                 (keep one dedicated partial-rope scratch per tensor class)",
                scratch.head_dim
            )));
        }
        if rope_dim % 2 != 0 || head_dim % rope_dim != 0 || !rope_dim.is_power_of_two() {
            return Err(KernelError::InvalidConfig(format!(
                "partial rope: rope_dim {rope_dim} must be an even power of two dividing \
                 head_dim {head_dim}"
            )));
        }
        let rh = rope_dim / 2;
        let tph = head_dim / rh;
        scratch.ensure_capacity(num_sh, stream)?;

        let cs_hit = scratch.cs_theta == theta
            && scratch.cs_positions.as_slice() == positions
            && scratch.cos_t.is_some()
            && scratch.sin_t.is_some();
        let (cos_t, sin_t) = if cs_hit {
            (
                scratch.cos_t.clone().unwrap(),
                scratch.sin_t.clone().unwrap(),
            )
        } else {
            let mut freqs = vec![0.0f32; seq_len * rh];
            for s in 0..seq_len {
                let pos = positions[s] as f32;
                for d in 0..rh {
                    freqs[s * rh + d] = pos / theta.powf(2.0 * d as f32 / rope_dim as f32);
                }
            }
            let mut cos_exp = vec![0.0f32; num_sh * rh];
            let mut sin_exp = vec![0.0f32; num_sh * rh];
            for s in 0..seq_len {
                for h in 0..n_heads {
                    let sh = s * n_heads + h;
                    for d in 0..rh {
                        let f = freqs[s * rh + d];
                        cos_exp[sh * rh + d] = f.cos() * self.mscale;
                        sin_exp[sh * rh + d] = f.sin() * self.mscale;
                    }
                }
            }
            let upload_vec = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>> {
                Ok(api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    .into())
            };
            let cos_t = upload_vec(cos_exp)?;
            let sin_t = upload_vec(sin_exp)?;
            scratch.cs_theta = theta;
            scratch.cs_positions = positions.to_vec();
            (cos_t, sin_t)
        };

        let z_tensor = scratch
            .z
            .take()
            .and_then(|arc| Arc::try_unwrap(arc).ok())
            .unwrap_or_else(|| {
                api::zeros::<f32>(&[scratch.cap_num_sh * scratch.head_dim])
                    .sync_on(stream)
                    .expect("RopeScratch: z fallback alloc failed")
            });
        let (z_t, _x, c_ret, s_ret) = unsafe {
            kernels::cutile_rope_interleaved_partial(
                z_tensor.partition([rh]),
                x_dev.clone(),
                cos_t,
                sin_t,
            )
            .generics(vec![rh.to_string(), tph.to_string()])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        if !cs_hit {
            scratch.cos_t = Some(c_ret);
            scratch.sin_t = Some(s_ret);
        }
        let z_arc = Arc::new(z_t.unpartition());
        scratch.z = Some(z_arc.clone());
        Ok(z_arc)
    }

    /// Fused RoPE-on-interleaved: ONE kernel replaces the
    /// deinterleave -> rope -> interleave chain (bitwise-equal output).
    ///
    /// Uses only the z output scratch and the cos/sin tables (which are
    /// pre-broadcast to [num_sh * half]); the x_first/x_second/out_first/
    /// out_second intermediates are eliminated entirely.
    pub fn forward_device_scratch_fused(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        positions: &[u32],
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
        scratch: &mut RopeScratch,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let num_sh = seq_len * n_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        let half = head_dim / 2;

        // Grow/shrink the output buffer to exactly num_sh * head_dim.
        scratch.ensure_capacity(num_sh, stream)?;

        // Cos/sin tables: same cache-and-broadcast logic as the 3-kernel
        // path (the fused kernel uses the same [num_sh * half] layout).
        let cs_hit = scratch.cs_theta == theta
            && scratch.cs_positions.as_slice() == positions
            && scratch.cos_t.is_some()
            && scratch.sin_t.is_some();
        let (cos_t, sin_t) = if cs_hit {
            (
                scratch.cos_t.clone().unwrap(),
                scratch.sin_t.clone().unwrap(),
            )
        } else {
            let mut freqs = vec![0.0f32; seq_len * half];
            for s in 0..seq_len {
                let pos = positions[s] as f32;
                for d in 0..half {
                    freqs[s * half + d] = pos / theta.powf(2.0 * d as f32 / head_dim as f32);
                }
            }
            let mut cos_exp = vec![0.0f32; num_sh * half];
            let mut sin_exp = vec![0.0f32; num_sh * half];
            for s in 0..seq_len {
                for h in 0..n_heads {
                    let sh = s * n_heads + h;
                    for d in 0..half {
                        let f = freqs[s * half + d];
                        cos_exp[sh * half + d] = f.cos() * self.mscale;
                        sin_exp[sh * half + d] = f.sin() * self.mscale;
                    }
                }
            }

            let upload_vec = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>> {
                Ok(api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                    .into())
            };

            let cos_t = upload_vec(cos_exp)?;
            let sin_t = upload_vec(sin_exp)?;
            scratch.cs_theta = theta;
            scratch.cs_positions = positions.to_vec();
            (cos_t, sin_t)
        };

        // x_dev is rank-1 flat [num_sh * head_dim] interleaved.
        let x_flat = x_dev.clone();

        // Reclaim the z output buffer (interleaved [num_sh * head_dim]).
        let z_tensor = scratch
            .z
            .take()
            .and_then(|arc| Arc::try_unwrap(arc).ok())
            .unwrap_or_else(|| {
                api::zeros::<f32>(&[scratch.cap_num_sh * scratch.head_dim])
                    .sync_on(stream)
                    .expect("RopeScratch: z fallback alloc failed")
            });

        // Fused kernel: 2*num_sh programs, z partitioned as [half] (or B-wide
        // tiles for non-pow2 halves).
        let (z_t, c_ret, s_ret) = if let Some((b, tph)) = Self::tile_geometry(head_dim) {
            let (z_t, _x, c_ret, s_ret) = unsafe {
                kernels::cutile_rope_interleaved_tiled(
                    z_tensor.partition([b]),
                    x_flat,
                    cos_t,
                    sin_t,
                )
                .generics(vec![b.to_string(), tph.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
            (z_t, c_ret, s_ret)
        } else {
            let (z_t, _x, c_ret, s_ret) = unsafe {
                kernels::cutile_rope_interleaved(z_tensor.partition([half]), x_flat, cos_t, sin_t)
                    .generics(vec![half.to_string()])
                    .async_on(stream)
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
            (z_t, c_ret, s_ret)
        };

        if !cs_hit {
            scratch.cos_t = Some(c_ret);
            scratch.sin_t = Some(s_ret);
        }

        let z_arc = Arc::new(z_t.unpartition());
        scratch.z = Some(z_arc.clone());
        Ok(z_arc)
    }

    /// Inner decode rotation using the pre-computed GPU table.
    ///
    /// Called from `forward_device_scratch` when `seq_len == 1` and the table
    /// has been populated.  Runs deinterleave -> `cutile_rope_from_table` ->
    /// interleave entirely on the GPU -- zero H2D transfers per call.
    #[allow(clippy::too_many_arguments)]
    fn forward_device_scratch_from_table(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        pos: i32,
        n_heads: usize,
        head_dim: usize,
        half: usize,
        cos_t: &Arc<Tensor<f32>>,
        sin_t: &Arc<Tensor<f32>>,
        scratch: &mut RopeScratch,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let _ = n_heads; // grid is derived from the pre-sized scratch tensors
        self.rope_launch_from_table(x_dev, pos, head_dim, half, cos_t, sin_t, scratch, stream)
    }

    /// Graph-stable decode rotation for CUDA-graph capture.
    ///
    /// Identical computation to `forward_device_scratch_from_table` but reads
    /// cos/sin from caller-managed ONE-ROW buffers (`cos_row`/`sin_row`,
    /// `[half]` elements each) and pins the kernel's `pos` argument to 0.
    ///
    /// Why: `cutile_rope_from_table` takes `pos` as a host launch scalar, so
    /// a CUDA graph captures the capture-time position and replays it stale
    /// on every subsequent step (all decoded tokens rotate at the first
    /// step's position). The caller refreshes the row buffers each step with
    /// `KvScatterWrite::gather_row_by_device_pos`, which reads the position
    /// from device memory at execution time -- the graph stays
    /// topology-stable and position-correct.
    ///
    /// `cos_row`/`sin_row` must be `[head_dim / 2]` elements matching the
    /// precomputed table's `half` (debug-asserted).
    pub fn forward_device_scratch_graph(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        n_heads: usize,
        head_dim: usize,
        cos_row: &Arc<Tensor<f32>>,
        sin_row: &Arc<Tensor<f32>>,
        scratch: &mut RopeScratch,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        let _ = n_heads; // grid is derived from the pre-sized scratch tensors
        let half = head_dim / 2;
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        debug_assert_eq!(
            self.table_half_dim, half,
            "row buffers must match the precomputed table's half dim"
        );
        debug_assert_eq!(
            cos_row.size(),
            half,
            "cos_row must hold exactly one table row"
        );
        debug_assert_eq!(
            sin_row.size(),
            half,
            "sin_row must hold exactly one table row"
        );
        self.rope_launch_from_table(x_dev, 0, head_dim, half, cos_row, sin_row, scratch, stream)
    }

    /// Batched per-row RoPE for ragged multi-request decode: ONE kernel
    /// launch rotates all `m` requests' Q (or K) tensor, reading each row
    /// directly from the strided projection output and writing the
    /// contiguous interleaved output `[m * n_heads * head_dim]`.
    ///
    /// `cos_rows`/`sin_rows` are the per-row gathered table rows
    /// (`[m * half]`, refreshed per step by the engine via
    /// `KvScatterWrite::gather_row_by_device_pos` -- the same precomputed
    /// table `forward_device_scratch`'s seq_len==1 fast path reads).  The
    /// rotation is the `cutile_rope_interleaved` math on those rows, so it
    /// is bit-identical per element to the per-request table rope this
    /// replaces (probe-gated in bench-decode-ops, "batched rope rows").
    ///
    /// `z` is a caller-managed reclaimed output buffer (the
    /// `RmsnormScratch`/`RopeScratch` pattern: `Some` is try_unwrapped when
    /// the previous caller dropped its Arc, giving a stable device address
    /// per m for CUDA-graph capture; a shared/undersized buffer falls back
    /// to a fresh allocation).  Power-of-two halves only; `src_stride`
    /// must be a multiple of `half`.
    pub fn forward_rows_batch(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        cos_rows: &Arc<Tensor<f32>>,
        sin_rows: &Arc<Tensor<f32>>,
        m: usize,
        n_heads: usize,
        head_dim: usize,
        src_stride: usize,
        z: &mut Option<Arc<Tensor<f32>>>,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        if !head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidConfig(format!(
                "head_dim must be even, got {head_dim}"
            )));
        }
        let half = head_dim / 2;
        if Self::tile_geometry(head_dim).is_some() {
            return Err(KernelError::InvalidConfig(format!(
                "forward_rows_batch: non-power-of-two halves (head_dim {head_dim}) not supported"
            )));
        }
        if src_stride % half != 0 {
            return Err(KernelError::InvalidConfig(format!(
                "src_stride {src_stride} not a multiple of half {half}"
            )));
        }
        if cos_rows.size() != m * half || sin_rows.size() != m * half {
            return Err(KernelError::DimensionMismatch {
                expected: m * half,
                got: cos_rows.size().min(sin_rows.size()),
            });
        }
        let n_out = m * n_heads * head_dim;
        let fresh = || -> Result<Tensor<f32>> {
            Ok(api::zeros::<f32>(&[n_out])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?)
        };
        let z_tensor = match z.take() {
            Some(arc) => match Arc::try_unwrap(arc) {
                Ok(t) if t.size() == n_out => t
                    .reshape(&[n_out])
                    .map_err(|e| KernelError::InvalidConfig(e.to_string()))?,
                Ok(_) => fresh()?,
                Err(arc_back) => {
                    *z = Some(arc_back);
                    fresh()?
                }
            },
            None => fresh()?,
        };
        let src_tiles = (src_stride / half) as i32;
        let (z_t, _x, _c, _s) = unsafe {
            kernels::cutile_rope_rows_batch(
                z_tensor.partition([half]),
                x_dev.clone(),
                cos_rows.clone(),
                sin_rows.clone(),
            )
            .generics(vec![
                half.to_string(),
                n_heads.to_string(),
                src_tiles.to_string(),
            ])
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };
        let z_arc = Arc::new(z_t.unpartition());
        *z = Some(z_arc.clone());
        Ok(z_arc)
    }

    /// Shared table-rotation launch: deinterleave -> `cutile_rope_from_table`
    /// with `pos` -> interleave, all on pre-allocated scratch buffers.
    #[allow(clippy::too_many_arguments)]
    fn rope_launch_from_table(
        &self,
        x_dev: &Arc<Tensor<f32>>,
        pos: i32,
        head_dim: usize,
        half: usize,
        cos_t: &Arc<Tensor<f32>>,
        sin_t: &Arc<Tensor<f32>>,
        scratch: &mut RopeScratch,
        stream: &Arc<Stream>,
    ) -> Result<Arc<Tensor<f32>>> {
        // Non-pow2 head dims: ONE tiled kernel replaces the 3-kernel chain
        // (whose [half] partitions cannot run). pos = 0 with caller-gathered
        // row buffers (the graph path) degenerates to row semantics.
        if let Some((b, tph)) = Self::tile_geometry(head_dim) {
            let z_tensor = scratch
                .z
                .take()
                .and_then(|arc| Arc::try_unwrap(arc).ok())
                .unwrap_or_else(|| {
                    api::zeros::<f32>(&[scratch.cap_num_sh * scratch.head_dim])
                        .sync_on(stream)
                        .expect("RopeScratch: z fallback alloc failed")
                });
            let (z_t, _x, _c, _s, _pos) = unsafe {
                kernels::cutile_rope_table_tiled(
                    z_tensor.partition([b]),
                    x_dev.clone(),
                    cos_t.clone(),
                    sin_t.clone(),
                    pos,
                )
                .generics(vec![b.to_string(), tph.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            };
            let z_arc = Arc::new(z_t.unpartition());
            scratch.z = Some(z_arc.clone());
            return Ok(z_arc);
        }

        let generics = vec![half.to_string()];

        let z_tensor = scratch
            .z
            .take()
            .and_then(|arc| Arc::try_unwrap(arc).ok())
            .unwrap_or_else(|| {
                api::zeros::<f32>(&[scratch.cap_num_sh * scratch.head_dim])
                    .sync_on(stream)
                    .expect("RopeScratch: z fallback alloc failed")
            });

        let x_first_flat = scratch.x_first.take().expect("RopeScratch x_first missing");
        let x_second_flat = scratch
            .x_second
            .take()
            .expect("RopeScratch x_second missing");
        let out_first_flat = scratch
            .out_first
            .take()
            .expect("RopeScratch out_first missing");
        let out_second_flat = scratch
            .out_second
            .take()
            .expect("RopeScratch out_second missing");

        let (x_first_dev, x_second_dev, _x) = unsafe {
            kernels::cutile_deinterleave(
                x_first_flat.partition([half]),
                x_second_flat.partition([half]),
                x_dev.clone(),
            )
            .generics(generics.clone())
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        let x_first_arc: Arc<Tensor<f32>> = Arc::new(x_first_dev.unpartition());
        let x_second_arc: Arc<Tensor<f32>> = Arc::new(x_second_dev.unpartition());

        let (out_f, out_s, xf_ret, xs_ret, _c, _s, _pos) = unsafe {
            kernels::cutile_rope_from_table(
                out_first_flat.partition([half]),
                out_second_flat.partition([half]),
                x_first_arc,
                x_second_arc,
                cos_t.clone(),
                sin_t.clone(),
                pos,
            )
            .generics(generics.clone())
            .async_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        let first_arc: Arc<Tensor<f32>> = Arc::new(out_f.unpartition());
        let second_arc: Arc<Tensor<f32>> = Arc::new(out_s.unpartition());

        let z_tensor_part = z_tensor.partition([half]);

        let (z_t, of_ret, os_ret) = unsafe {
            kernels::cutile_interleave(z_tensor_part, first_arc, second_arc)
                .generics(vec![half.to_string()])
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        // All kernels queued async; GPU stream ordering ensures correctness.
        // Caller is responsible for synchronising before any CPU read.
        scratch.x_first = Some(Arc::try_unwrap(xf_ret).expect("xf_ret not unique"));
        scratch.x_second = Some(Arc::try_unwrap(xs_ret).expect("xs_ret not unique"));
        scratch.out_first = Some(Arc::try_unwrap(of_ret).expect("of_ret not unique"));
        scratch.out_second = Some(Arc::try_unwrap(os_ret).expect("os_ret not unique"));

        let z_arc = Arc::new(z_t.unpartition());
        scratch.z = Some(z_arc.clone());
        Ok(z_arc)
    }

    /// Shared rotation apply: splits `x` into halves, runs the GPU kernel,
    /// and reconstructs `x` in-place.
    fn apply_rotation(
        &self,
        x: &mut [f32],
        num_sh: usize,
        head_dim: usize,
        half: usize,
        cos_exp: Vec<f32>,
        sin_exp: Vec<f32>,
    ) -> Result<()> {
        // Split x into first-half and second-half flat vectors.
        let mut x_first = vec![0.0f32; num_sh * half];
        let mut x_second = vec![0.0f32; num_sh * half];
        for sh in 0..num_sh {
            let base = sh * head_dim;
            x_first[sh * half..(sh + 1) * half].copy_from_slice(&x[base..base + half]);
            x_second[sh * half..(sh + 1) * half].copy_from_slice(&x[base + half..base + head_dim]);
        }

        let stream = &self.stream;
        let n = num_sh * half;

        let out_first_t = api::zeros::<f32>(&[n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([half]);

        let out_second_t = api::zeros::<f32>(&[n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([half]);

        let upload = |v: Vec<f32>| -> Result<Arc<Tensor<f32>>> {
            Ok(api::copy_host_vec_to_device(&Arc::new(v))
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .into())
        };

        let x_first_t = upload(x_first)?;
        let x_second_t = upload(x_second)?;
        let cos_t = upload(cos_exp)?;
        let sin_t = upload(sin_exp)?;

        let generics = vec![half.to_string()];

        let (out_f, out_s, _xf, _xs, _c, _s) = kernels::cutile_rope_kernel(
            out_first_t,
            out_second_t,
            x_first_t,
            x_second_t,
            cos_t,
            sin_t,
        )
        .generics(generics)
        .sync_on(stream)
        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host_first: Vec<f32> = out_f
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host_second: Vec<f32> = out_s
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        // Reconstruct x from first and second halves.
        for sh in 0..num_sh {
            let base = sh * head_dim;
            x[base..base + half].copy_from_slice(&host_first[sh * half..(sh + 1) * half]);
            x[base + half..base + head_dim]
                .copy_from_slice(&host_second[sh * half..(sh + 1) * half]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod partial_tests {
    use super::*;

    fn dev_stream() -> (Arc<Device>, Arc<Stream>) {
        let device = Arc::new(Device::new(0).expect("cuda device"));
        let stream = device
            .primary_context()
            .expect("ctx")
            .new_stream()
            .expect("stream");
        (device, stream)
    }

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let h = (seed.wrapping_mul(i as u64 + 1)).wrapping_mul(6364136223846793005);
                ((h >> 33) as i32 % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    /// The CPU reference = the host attn bridge's exact op sequence:
    /// gather the first rope_dim channels per head, run CpuRoPE at
    /// head_dim = rope_dim (split-half within the rope portion), scatter
    /// back, tail untouched.
    fn partial_rope_ref(
        x: &[f32],
        m: usize,
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        positions: &[u32],
        theta: f32,
    ) -> Vec<f32> {
        let mut out = x.to_vec();
        let half = rope_dim / 2;
        for s in 0..m {
            let pos = positions[s] as f32;
            for h in 0..heads {
                let off = (s * heads + h) * head_dim;
                for d in 0..half {
                    let freq = pos / theta.powf(2.0 * d as f32 / rope_dim as f32);
                    let cos_val = freq.cos();
                    let sin_val = freq.sin();
                    let x0 = out[off + d];
                    let x1 = out[off + d + half];
                    out[off + d] = x0 * cos_val - x1 * sin_val;
                    out[off + d + half] = x0 * sin_val + x1 * cos_val;
                }
            }
        }
        out
    }

    /// The Bonsai/qwen35 shape: head_dim 256, rope over the first 64.
    #[test]
    fn partial_rope_matches_cpu() {
        let (_d, stream) = dev_stream();
        let (m, heads, head_dim, rope_dim) = (5usize, 3usize, 256usize, 64usize);
        let theta = 10000.0f32;
        let x = rand_vec(m * heads * head_dim, 42);
        let positions: Vec<u32> = vec![0, 1, 2, 37, 511];
        let x_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(x.clone()))
            .sync_on(&stream)
            .expect("upload")
            .into();
        let rope = CutileRoPE::new().expect("rope");
        let mut scratch = RopeScratch::new(&stream, 1, head_dim).expect("scratch");
        let out = rope
            .forward_device_scratch_partial(
                &x_dev,
                &positions,
                m,
                heads,
                head_dim,
                rope_dim,
                theta,
                &mut scratch,
                &stream,
            )
            .expect("partial rope");
        let got = out.to_host_vec().sync_on(&stream).expect("download");
        let want = partial_rope_ref(&x, m, heads, head_dim, rope_dim, &positions, theta);
        for i in 0..want.len() {
            assert!(
                (got[i] - want[i]).abs() < 1e-6,
                "partial rope [{i}]: gpu={} cpu={}",
                got[i],
                want[i]
            );
        }
    }
}
