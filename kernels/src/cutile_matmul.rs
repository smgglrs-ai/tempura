use crate::{KernelError, MatMul, Result, VerificationTier};
use cuda_core::{Device, Stream};
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel, ToHostVec};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use std::sync::Arc;

/// TEMPURA_GEMV_SITE_TRACE=1: log every coalesced-GEMV launch site with its
/// (n, k_pad) and the cumulative cutile JIT-compile count. One line per
/// launch; the offline analysis counts distinct k_pads per site and shape
/// changes (each shape change at a SHARED site is a LaunchSite probe miss --
/// the L1 cache path, or a real recompile when cold).
fn gemv_site_trace(site: &str, n: usize, k_pad: usize) {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var("TEMPURA_GEMV_SITE_TRACE").is_ok()) {
        eprintln!(
            "[gemv-site] {site} n={n} k_pad={k_pad} jit={}",
            cutile::tile_kernel::jit_compile_count()
        );
    }
}

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// GEMM: z = x @ y
    /// Shapes: z: [M, N], x: [M, K], y: [K, N]
    /// Tile dimensions: BM, BN, BK; K must be divisible by BK.
    #[cutile::entry()]
    pub fn cutile_gemm<const BM: i32, const BN: i32, const BK: i32, const K: i32>(
        z: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, K] }>,
        y: &Tensor<f32, { [K, -1] }>,
    ) {
        let part_x = x.partition(shape![BM, BK]);
        let part_y = y.partition(shape![BK, BN]);
        let pid_m = program_id(0);
        let pid_n = program_id(1);
        let mut tile_z = load_tile_mut(z);
        for i in 0i32..(K / BK) {
            let tile_x = part_x.load([pid_m, i]);
            let tile_y = part_y.load([i, pid_n]);
            tile_z = mma(tile_x, tile_y, tile_z);
        }
        z.store(tile_z);
    }

    /// GEMM with B transposed: z = x @ y^T
    /// Shapes: z: [M, N], x: [M, K], y: [N, K]
    /// Tile dimensions: BM, BN, BK; K must be divisible by BK.
    /// GEMM with B transposed: z = x @ y^T
    /// Accumulator starts at 0 in registers -- caller need NOT pre-zero z.
    #[cutile::entry()]
    pub fn cutile_gemm_b_transposed<const BM: i32, const BN: i32, const BK: i32, const K: i32>(
        z: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, K] }>,
        y: &Tensor<f32, { [-1, K] }>,
    ) {
        let part_x = x.partition(shape![BM, BK]);
        let part_y = y.partition(shape![BN, BK]);
        let pid_m = program_id(0);
        let pid_n = program_id(1);
        // Zero accumulator in registers -- no memory load, no pre-zero of z required.
        let mut tile_z: Tile<f32, { [BM, BN] }> = broadcast_scalar(0.0f32, shape![BM, BN]);
        for i in 0i32..(K / BK) {
            let tile_x = part_x.load([pid_m, i]);
            let tile_y = part_y.load([pid_n, i]);
            tile_z = mma(tile_x, tile_y.transpose(), tile_z);
        }
        z.store(tile_z);
    }

    /// GEMV: z[N_BLOCK] = x[0, 0..K] * y[pid_n*N_BLOCK..(pid_n+1)*N_BLOCK, 0..K]
    ///
    /// Replaces the BM=1 GEMM path for M=1 (decode) with an element-wise
    /// multiply + reduce_sum pattern that maps efficiently to GPU vector units
    /// instead of forcing scalar FMA fallback through MMA with BM=1 tiles.
    ///
    /// Shapes: z: [N_BLOCK] output tile for this block, x: [1, K] activation
    /// row (only row 0 is read), y: [N, K] weight matrix (B-transposed layout).
    /// K must be divisible by BK.
    ///
    /// Grid: (ceil(N / N_BLOCK), 1, 1) -- one block per output tile.
    ///
    /// Throughput: for N=2560, K=4096, N_BLOCK=64, BK=64 this launches 40 blocks
    /// each doing 64 iterations of a [64x64] element multiply + reduce_sum,
    /// fully utilizing warp-level vector lanes instead of the ~1.8 GFLOPS
    /// scalar fallback from the MMA BM=1 path.
    #[cutile::entry()]
    pub fn cutile_gemv<const N_BLOCK: i32, const BK: i32, const K: i32>(
        z: &mut Tensor<f32, { [N_BLOCK] }>,
        x: &Tensor<f32, { [-1, K] }>,
        y: &Tensor<f32, { [-1, K] }>,
    ) {
        let pid_n = program_id(0);
        // Partition x as [1, BK] tiles (only row 0 is the activation).
        let part_x = x.partition(shape![1, BK]);
        // Partition weight as [N_BLOCK, BK] tiles -- one N-slice per block.
        let part_y = y.partition(shape![N_BLOCK, BK]);
        // Accumulate element-wise products in [N_BLOCK, BK] space across all K
        // tiles, then reduce once at the end.  Keeping the accumulator in 2-D
        // avoids a type mismatch between Tile<f32, {[N_BLOCK]}> (const-generic
        // type) and the concrete Tile<f32, {[64]}> that reduce_sum returns after
        // JIT instantiation with N_BLOCK=64.
        let mut acc: Tile<f32, { [N_BLOCK, BK] }> = broadcast_scalar(0.0f32, shape![N_BLOCK, BK]);
        for i in 0i32..(K / BK) {
            // Load [1, BK] activation tile and broadcast to [N_BLOCK, BK].
            let tile_x: Tile<f32, { [1, BK] }> = part_x.load([0i32, i]);
            let tile_x_bc: Tile<f32, { [N_BLOCK, BK] }> = tile_x.broadcast(shape![N_BLOCK, BK]);
            // Load [N_BLOCK, BK] weight tile.
            let tile_y: Tile<f32, { [N_BLOCK, BK] }> = part_y.load([pid_n, i]);
            // Element-wise multiply and accumulate -- same type throughout.
            acc = acc + tile_y * tile_x_bc;
        }
        // Reduce BK dimension -> [N_BLOCK] after all K tiles are processed.
        let result: Tile<f32, { [N_BLOCK] }> = reduce_sum(acc, 1i32);
        z.store(result);
    }

    /// Coalesced GEMV: z[n] = x[0, 0..K] * y[n, 0..K]
    ///
    /// One program per output element (grid = N). Each program loads
    /// y[pid_n, i*BK:(i+1)*BK] -- a contiguous BK-element slice from a single
    /// row of the weight matrix. This eliminates the strided access pattern of
    /// `cutile_gemv` which loaded [N_BLOCK, BK] tiles with N_BLOCK rows
    /// simultaneously (stride K between consecutive rows in row-major storage).
    ///
    /// Shapes: z: [1] per program, x: [1, K] activation, y: [N, K] weights.
    /// K must be divisible by BK.
    ///
    /// Grid: (N, 1, 1) -- one program per output neuron.
    ///
    /// Access pattern: part_y.load([pid_n, i]) loads y[pid_n, i*BK:(i+1)*BK],
    /// which is BK contiguous floats in one row. Fully coalesced at 1.79 TB/s.
    #[cutile::entry()]
    pub fn cutile_gemv_coalesced<const BK: i32, const K: i32>(
        z: &mut Tensor<f32, { [1] }>,
        x: &Tensor<f32, { [-1, K] }>,
        y: &Tensor<f32, { [-1, K] }>,
    ) {
        let pid_n = program_id(0);
        let part_x = x.partition(shape![1, BK]);
        let part_y = y.partition(shape![1, BK]);
        let mut acc: Tile<f32, { [1, BK] }> = broadcast_scalar(0.0f32, shape![1, BK]);
        for i in 0i32..(K / BK) {
            // Load BK elements from activation row 0 -- same for all programs.
            let tile_x: Tile<f32, { [1, BK] }> = part_x.load([0i32, i]);
            // Load BK contiguous elements from row pid_n of the weight matrix.
            // y[pid_n, i*BK:(i+1)*BK] is a contiguous slice in row-major storage.
            let tile_y: Tile<f32, { [1, BK] }> = part_y.load([pid_n, i]);
            acc = acc + tile_y * tile_x;
        }
        // Reduce [1, BK] -> [1] by collapsing the BK dimension.
        let result: Tile<f32, { [1] }> = reduce_sum(acc, 1i32);
        z.store(result);
    }
}

/// GPU-accelerated Matrix Multiplication using NVIDIA cuTile Rust (`cutile-rs`).
///
/// Executes on standard stable Rust toolchain without custom compiler backends.
pub struct CutileMatMul {
    device: Arc<Device>,
    stream: Arc<Stream>,
}

unsafe impl Send for CutileMatMul {}
unsafe impl Sync for CutileMatMul {}

impl CutileMatMul {
    /// Initialize with the default CUDA device (ordinal 0).
    pub fn new() -> Result<Self> {
        Self::with_device(0)
    }

    /// Initialize with a specific CUDA device ordinal.
    pub fn with_device(ordinal: usize) -> Result<Self> {
        enable_jit_disk_cache_once();
        let device =
            Arc::new(Device::new(ordinal).map_err(|e| KernelError::InvalidConfig(e.to_string()))?);
        let stream = device
            .primary_context()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .new_stream()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self { device, stream })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }
}

const BM: usize = 64;
const BN: usize = 64;
const BK: usize = 16;

/// Enable cutile's persistent on-disk cubin cache (~/.cache/cutile/kernels,
/// content-addressed over the serialized Tile IR + toolchain fingerprint)
/// once per process, at the first cutile context creation. Off by default
/// upstream; every store I/O failure is soft (counted, logged, compile
/// proceeds), so this can never turn a working launch into a failing one.
/// Makes RESTARTS skip the JIT compile storm entirely (the same cubins are
/// served from disk). TEMPURA_NO_CUTILE_DISK_CACHE=1 bisects off.
fn enable_jit_disk_cache_once() {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        if std::env::var_os("TEMPURA_NO_CUTILE_DISK_CACHE").is_some() {
            return;
        }
        match cutile::jit_cache::enable_default() {
            Ok(()) => eprintln!("[cutile] JIT disk cache enabled (~/.cache/cutile/kernels)"),
            Err(e) => eprintln!(
                "[cutile] JIT disk cache unavailable ({e}); compiles stay in-process only"
            ),
        }
    });
}

/// Round up to the next power-of-2 >= x. Required: cuTile JIT on sm_120
/// rejects non-power-of-2 K const generics in MMA-accumulation loops.
fn next_pow2(x: usize) -> usize {
    if x <= 1 {
        return 1;
    }
    1usize << (usize::BITS - (x - 1).leading_zeros()) as usize
}

// Decode/GEMV path (m == 1): dedicated split-K kernel, one block per N_BLOCK
// output neurons.  BK_GEMV=64 gives wider vector operations than the 16-wide
// BK used in the square GEMM, and avoids the ~1.8 GFLOPS scalar FMA fallback
// that the hardware MMA units impose on BM=1 tiles.
const N_BLOCK_GEMV: usize = 64;
const BK_GEMV: usize = 64;

// Coalesced GEMV path (m == 1): one program per output element.
// BK=512: 1475 GB/s on the f32 lm_head (82% of the 5090's peak) vs 709 GB/s
// at the old BK=128 -- the [1, BK] tile load is the only memory transaction
// per iteration, so bigger BK = fewer, longer per-program chains (real-
// weights sweep in bench-decode-ops, 2026-10-28; BK=1024 is no better).
// Requires k_pad % BK_GEMV_COALESCED == 0; fall back to forward_gemv_d2d_into
// for shapes where this is not satisfied (uncommon in practice: K >= 512
// holds for real LLM hidden sizes).
const BK_GEMV_COALESCED: usize = 512;

impl MatMul for CutileMatMul {
    fn verification_tier(&self) -> VerificationTier {
        VerificationTier::Tested
    }

    fn forward(
        &self,
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if b.len() != k * n {
            return Err(KernelError::DimensionMismatch {
                expected: k * n,
                got: b.len(),
            });
        }
        if output.len() != m * n {
            return Err(KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        // Pad K to multiple of BK if necessary
        let k_pad = next_pow2(k.div_ceil(BK) * BK);
        let (a_vec, b_vec) = if k_pad == k {
            (Arc::new(a.to_vec()), Arc::new(b.to_vec()))
        } else {
            let mut a_padded = vec![0.0f32; m * k_pad];
            for r in 0..m {
                a_padded[r * k_pad..r * k_pad + k].copy_from_slice(&a[r * k..(r + 1) * k]);
            }
            let mut b_padded = vec![0.0f32; k_pad * n];
            for r in 0..k {
                b_padded[r * n..(r + 1) * n].copy_from_slice(&b[r * n..(r + 1) * n]);
            }
            (Arc::new(a_padded), Arc::new(b_padded))
        };

        let stream = &self.stream;

        // Allocate and partition output tensor
        let z = api::zeros::<f32>(&[m, n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([BM, BN]);

        // Upload and reshape input tensors
        let x: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&a_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[m, k_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let y: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&b_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[k_pad, n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let generics = vec![
            BM.to_string(),
            BN.to_string(),
            BK.to_string(),
            k_pad.to_string(),
        ];

        let (z, _x, _y) = kernels::cutile_gemm(z, x, y)
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host: Vec<f32> = z
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        output.copy_from_slice(&host);
        Ok(())
    }

    fn forward_b_transposed(
        &self,
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if b.len() != n * k {
            return Err(KernelError::DimensionMismatch {
                expected: n * k,
                got: b.len(),
            });
        }
        if output.len() != m * n {
            return Err(KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        if m == 1 {
            return self.forward_gemv(a, b, output, n, k);
        }

        // Pad K to multiple of BK if necessary
        let k_pad = next_pow2(k.div_ceil(BK) * BK);
        let (a_vec, b_vec) = if k_pad == k {
            (Arc::new(a.to_vec()), Arc::new(b.to_vec()))
        } else {
            let mut a_padded = vec![0.0f32; m * k_pad];
            for r in 0..m {
                a_padded[r * k_pad..r * k_pad + k].copy_from_slice(&a[r * k..(r + 1) * k]);
            }
            let mut b_padded = vec![0.0f32; n * k_pad];
            for r in 0..n {
                b_padded[r * k_pad..r * k_pad + k].copy_from_slice(&b[r * k..(r + 1) * k]);
            }
            (Arc::new(a_padded), Arc::new(b_padded))
        };

        let stream = &self.stream;

        let z = api::zeros::<f32>(&[m, n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([BM, BN]);

        let x: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&a_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[m, k_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let y: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&b_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[n, k_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let generics = vec![
            BM.to_string(),
            BN.to_string(),
            BK.to_string(),
            k_pad.to_string(),
        ];

        let (z, _x, _y) = kernels::cutile_gemm_b_transposed(z, x, y)
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host: Vec<f32> = z
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        output.copy_from_slice(&host);
        Ok(())
    }
}

impl CutileMatMul {
    /// GEMM with B pre-uploaded to the GPU: z = a @ b^T.
    ///
    /// Shapes: z[M, N] = a[M, K_raw] @ b[N, K_pad]^T.
    /// `a` is supplied from the host each call; `b_device` is resident on the GPU.
    /// `k_raw` is the logical K size; `k_pad` is the padded K the tensor was uploaded with
    /// (must be a multiple of BK = 8 and match the tensor's actual column count).
    pub fn forward_bt_device_b(
        &self,
        a: &[f32],
        b_device: &Arc<Tensor<f32>>,
        output: &mut [f32],
        m: usize,
        n: usize,
        k_raw: usize,
        k_pad: usize,
    ) -> Result<()> {
        if a.len() != m * k_raw {
            return Err(KernelError::DimensionMismatch {
                expected: m * k_raw,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        // Pad A to k_pad if necessary so the kernel sees [M, K_pad].
        let a_vec: Arc<Vec<f32>> = if k_pad == k_raw {
            Arc::new(a.to_vec())
        } else {
            let mut padded = vec![0.0f32; m * k_pad];
            for r in 0..m {
                padded[r * k_pad..r * k_pad + k_raw]
                    .copy_from_slice(&a[r * k_raw..(r + 1) * k_raw]);
            }
            Arc::new(padded)
        };

        let stream = &self.stream;

        let z = api::zeros::<f32>(&[m, n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([BM, BN]);

        let x: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&a_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[m, k_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        // Clone the Arc so b_device keeps its reference after the kernel takes ownership.
        let y = Arc::clone(b_device);

        let generics = vec![
            BM.to_string(),
            BN.to_string(),
            BK.to_string(),
            k_pad.to_string(),
        ];

        let (z, _x, _y) = kernels::cutile_gemm_b_transposed(z, x, y)
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host: Vec<f32> = z
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        output.copy_from_slice(&host);
        Ok(())
    }
}

impl CutileMatMul {
    /// Both A and B are already on device -- no host-to-device upload needed.
    ///
    /// A: [M, K] on device, B: [N, K] on device (B-transposed layout).
    /// Writes [M, N] result to `output` on the host.
    pub fn forward_bt_device(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        output: &mut Vec<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let k_pad = next_pow2(k.div_ceil(BK) * BK);
        let stream = &self.stream;

        let z = api::zeros::<f32>(&[m, n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([BM, BN]);

        let generics = vec![
            BM.to_string(),
            BN.to_string(),
            BK.to_string(),
            k_pad.to_string(),
        ];

        let (z, _a, _b) = kernels::cutile_gemm_b_transposed(z, Arc::clone(a), Arc::clone(b))
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host: Vec<f32> = z
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        *output = host;
        Ok(())
    }

    /// A on host, B already on device -- only A is uploaded.
    ///
    /// A: [M, K] on host, B: [N, K] on device (B-transposed layout).
    /// Writes [M, N] result to `output` on the host.
    pub fn forward_bt_a_host_b_device(
        &self,
        a: &[f32],
        b: &Arc<Tensor<f32>>,
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        let k_pad = next_pow2(k.div_ceil(BK) * BK);
        let stream = &self.stream;

        let a_vec = if k_pad == k {
            Arc::new(a.to_vec())
        } else {
            let mut padded = vec![0.0f32; m * k_pad];
            for r in 0..m {
                padded[r * k_pad..r * k_pad + k].copy_from_slice(&a[r * k..(r + 1) * k]);
            }
            Arc::new(padded)
        };

        let x: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&a_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[m, k_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let z = api::zeros::<f32>(&[m, n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([BM, BN]);

        let generics = vec![
            BM.to_string(),
            BN.to_string(),
            BK.to_string(),
            k_pad.to_string(),
        ];

        let (z, _x, _b) = kernels::cutile_gemm_b_transposed(z, x, Arc::clone(b))
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let host: Vec<f32> = z
            .unpartition()
            .to_host_vec()
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        output.copy_from_slice(&host);
        Ok(())
    }

    /// GEMV path for `forward_b_transposed` when m == 1.
    ///
    /// Uses the dedicated `cutile_gemv` split-K kernel: one block per
    /// N_BLOCK_GEMV output neurons, BK_GEMV=64 K-tiles.  Each block computes
    /// N_BLOCK_GEMV dot products via element-wise multiply + reduce_sum over
    /// [N_BLOCK, BK] tiles, fully utilising warp-level vector lanes instead of
    /// the ~1.8 GFLOPS scalar FMA fallback from MMA with BM=1.
    fn forward_gemv(
        &self,
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        n: usize,
        k: usize,
    ) -> Result<()> {
        // Choose BK: use coalesced (BK=128) when k_pad divides evenly; otherwise
        // fall back to strided GEMV (BK=64) for very small K values.
        let k_pad_coalesced = next_pow2(k.div_ceil(BK_GEMV_COALESCED) * BK_GEMV_COALESCED);
        let use_coalesced = k_pad_coalesced.is_multiple_of(BK_GEMV_COALESCED);

        let k_pad = if use_coalesced {
            k_pad_coalesced
        } else {
            next_pow2(k.div_ceil(BK_GEMV) * BK_GEMV)
        };

        let a_vec: Arc<Vec<f32>> = if k_pad == k {
            Arc::new(a.to_vec())
        } else {
            // Pad activation to [1, k_pad] -- row 0 is the only row.
            let mut padded = vec![0.0f32; k_pad];
            padded[..k].copy_from_slice(a);
            Arc::new(padded)
        };

        let b_vec: Arc<Vec<f32>> = if k_pad == k {
            Arc::new(b.to_vec())
        } else {
            let mut padded = vec![0.0f32; n * k_pad];
            for r in 0..n {
                padded[r * k_pad..r * k_pad + k].copy_from_slice(&b[r * k..(r + 1) * k]);
            }
            Arc::new(padded)
        };

        let stream = &self.stream;

        // Activation: [1, k_pad].
        let x: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&a_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[1, k_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        // Weight: [n, k_pad].
        let y: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&b_vec)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .reshape(&[n, k_pad])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .into();

        let host: Vec<f32> = if use_coalesced {
            // One program per output element, BK=128 contiguous K-elements per load.
            let z = api::zeros::<f32>(&[n])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .partition([1]);
            let generics = vec![BK_GEMV_COALESCED.to_string(), k_pad.to_string()];
            let (z, _x, _y) = kernels::cutile_gemv_coalesced(z, x, y)
                .generics(generics)
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            z.unpartition()
                .to_host_vec()
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        } else {
            // Fall back to strided GEMV for small K (k_pad < 128).
            let z = api::zeros::<f32>(&[n])
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                .partition([N_BLOCK_GEMV]);
            let generics = vec![
                N_BLOCK_GEMV.to_string(),
                BK_GEMV.to_string(),
                k_pad.to_string(),
            ];
            let (z, _x, _y) = kernels::cutile_gemv(z, x, y)
                .generics(generics)
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
            z.unpartition()
                .to_host_vec()
                .sync_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        output.copy_from_slice(&host);
        Ok(())
    }

    /// Device-to-device GEMM reusing a caller-supplied pre-allocated output buffer.
    ///
    /// `out` must contain exactly mxn elements (typically pre-allocated as a 1-D
    /// tensor via `api::zeros::<f32>(&[n])`). It is zeroed in-place then reshaped
    /// to `[m, n]` -- no new device allocation is made. Returns the filled tensor
    /// as an `Arc` so the caller can store a clone in a scratch pool and later
    /// reclaim the underlying `Tensor<f32>` via `Arc::try_unwrap` once its
    /// reference count drops to one.
    pub fn forward_bt_d2d_into(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        out: Tensor<f32>,
        m: usize,
        n: usize,
        k_pad: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let stream = &self.stream;

        // Kernel initializes accumulator to 0 in registers -- no fill needed.
        let z = out
            .reshape(&[m, n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([BM, BN]);

        let generics = vec![
            BM.to_string(),
            BN.to_string(),
            BK.to_string(),
            k_pad.to_string(),
        ];

        let (z, _a, _b) = kernels::cutile_gemm_b_transposed(z, Arc::clone(a), Arc::clone(b))
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        let flat = z
            .unpartition()
            .reshape(&[m * n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(flat))
    }

    /// Non-blocking variant of `forward_bt_d2d_into`.
    ///
    /// Enqueues the GEMM kernel on the stream and returns immediately -- the GPU
    /// may still be writing to the output tensor when this function returns.
    /// The caller MUST call `sync_stream()` before reading the result on the CPU.
    ///
    /// GPU operations submitted to the same stream after this call are correctly
    /// ordered (CUDA stream in-order guarantee), so chaining subsequent GPU ops
    /// that consume the returned tensor is safe without an explicit sync.
    ///
    /// # Safety
    ///
    /// The returned tensor's device memory is written asynchronously. Do not read
    /// it on the CPU until `sync_stream()` has been called.
    pub unsafe fn submit_bt_d2d_into(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        out: Tensor<f32>,
        m: usize,
        n: usize,
        k_pad: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let stream = &self.stream;

        // reshape + partition are CPU-side ops on already-allocated device memory.
        let z = out
            .reshape(&[m, n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([BM, BN]);

        let generics = vec![
            BM.to_string(),
            BN.to_string(),
            BK.to_string(),
            k_pad.to_string(),
        ];

        // Enqueue without waiting: same as sync_on minus the stream.synchronize().
        // SAFETY: caller guarantees sync_stream() before CPU reads.
        let (z, _a, _b) = unsafe {
            kernels::cutile_gemm_b_transposed(z, Arc::clone(a), Arc::clone(b))
                .generics(generics)
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        Ok(Arc::new(z.unpartition()))
    }

    /// Block the calling thread until all pending work on this matmul's CUDA stream
    /// completes.
    ///
    /// Call this after one or more `submit_bt_d2d_into` calls to ensure the GPU
    /// has finished writing output tensors before they are read on the CPU.
    pub fn sync_stream(&self) -> Result<()> {
        // SAFETY: the stream belongs to this struct's device; the device context
        // is current because we created the stream from it.
        unsafe {
            self.stream
                .synchronize()
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))
        }
    }

    /// Full device-to-device: A and B on device, output stays on device.
    ///
    /// A: [M, K] on device, B: [N, K] on device (B-transposed layout).
    /// Returns [M, N] tensor on device -- no host round-trip.
    pub fn forward_bt_device_to_device(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let k_pad = next_pow2(k.div_ceil(BK) * BK);
        let stream = &self.stream;

        let z = api::zeros::<f32>(&[m, n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([BM, BN]);

        let generics = vec![
            BM.to_string(),
            BN.to_string(),
            BK.to_string(),
            k_pad.to_string(),
        ];

        let (z, _a, _b) = kernels::cutile_gemm_b_transposed(z, Arc::clone(a), Arc::clone(b))
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        // Flatten to rank-1 [m*n] so callers (elementwise, RoPE, etc.) get a
        // single-stride tensor regardless of whether m==1 or m>1.
        let flat = z
            .unpartition()
            .reshape(&[m * n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(flat))
    }

    /// Device-to-device GEMV for the M=1 decode path.
    ///
    /// A: [1, K_pad] on device (single activation row), B: [N, K_pad] on device
    /// (B-transposed weight layout). K_pad must be divisible by BK_GEMV (64).
    /// Returns a [N] tensor on device -- no host round-trip.
    ///
    /// Uses `cutile_gemv` instead of `cutile_gemm_b_transposed` to avoid the
    /// ~500x slowdown from hardware MMA rejecting BM=1 tiles and falling back
    /// to scalar FMA.
    pub fn forward_gemv_device_to_device(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        n: usize,
        k_pad: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        debug_assert!(
            k_pad.is_multiple_of(BK_GEMV),
            "k_pad={k_pad} must be divisible by BK_GEMV={BK_GEMV}"
        );
        let stream = &self.stream;

        let z = api::zeros::<f32>(&[n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([N_BLOCK_GEMV]);

        let generics = vec![
            N_BLOCK_GEMV.to_string(),
            BK_GEMV.to_string(),
            k_pad.to_string(),
        ];

        let (z, _a, _b) = kernels::cutile_gemv(z, Arc::clone(a), Arc::clone(b))
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        // reshape(&[n]) collapses any partition-stride metadata so downstream
        // kernels (cutile_deinterleave, etc.) see a true rank-1 (1-stride) tensor.
        let out = z
            .unpartition()
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(out))
    }

    /// Device-to-device GEMV reusing a caller-supplied pre-allocated output buffer.
    ///
    /// Analogous to `forward_bt_d2d_into` but for the M=1 GEMV path.  `out`
    /// must hold at least `n` f32 elements (pre-allocated as a 1-D tensor via
    /// `api::zeros::<f32>(&[n])`).  It is reshaped to `[n]` in-place -- no new
    /// device allocation is made.  Returns the filled tensor as an `Arc` so the
    /// caller can store a clone in a scratch pool.
    ///
    /// K_pad must be divisible by BK_GEMV (64).
    pub fn forward_gemv_d2d_into(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        out: Tensor<f32>,
        n: usize,
        k_pad: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        debug_assert!(
            k_pad.is_multiple_of(BK_GEMV),
            "k_pad={k_pad} must be divisible by BK_GEMV={BK_GEMV}"
        );
        let stream = &self.stream;

        // Kernel initialises its accumulator to 0 in registers -- the output
        // tensor does not need to be zeroed first.
        let z = out
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([N_BLOCK_GEMV]);

        let generics = vec![
            N_BLOCK_GEMV.to_string(),
            BK_GEMV.to_string(),
            k_pad.to_string(),
        ];

        let (z, _a, _b) = kernels::cutile_gemv(z, Arc::clone(a), Arc::clone(b))
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        // reshape(&[n]) collapses partition-stride metadata for downstream kernels.
        let out = z
            .unpartition()
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(out))
    }

    /// Coalesced device-to-device GEMV -- fresh output allocation.
    ///
    /// One program per output element (grid N). Each program loads BK=128
    /// contiguous elements from one row of y, eliminating the N_BLOCK-row
    /// strided access of `forward_gemv_device_to_device`.
    ///
    /// K_pad must be divisible by BK_GEMV_COALESCED (128). For shapes that
    /// don't satisfy this, use `forward_gemv_device_to_device` instead.
    pub fn forward_gemv_coalesced_d2d(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        n: usize,
        k_pad: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        // The kernel's BK falls back to 128 for k_pad not divisible by
        // 512 (the original debug_assert checked 512 and fired on the
        // 128-divisible shapes the fallback exists for -- found by the
        // mla-fast2 tiny-config decode path, k_pad=256).
        let bk = if k_pad.is_multiple_of(512) {
            512usize
        } else {
            128usize
        };
        debug_assert!(
            k_pad.is_multiple_of(bk),
            "k_pad={k_pad} must be divisible by bk={bk}"
        );
        let stream = &self.stream;
        gemv_site_trace("shared_alloc", n, k_pad);

        // Partition into 1-element tiles so each program writes one output float.
        let z = api::zeros::<f32>(&[n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([1]);

        // BK=512 when the shape allows (1475 GB/s vs 709 at 128); fall back
        // to 128 for small-k shapes so the divisibility assert never fires.
        let bk = if k_pad.is_multiple_of(512) {
            512usize
        } else {
            128
        };
        let generics = vec![bk.to_string(), k_pad.to_string()];

        let (z, _a, _b) = kernels::cutile_gemv_coalesced(z, Arc::clone(a), Arc::clone(b))
            .generics(generics)
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;

        // Explicit reshape to rank-1 [n]: unpartition() may leave partition
        // stride metadata that cuTile counts as a second stride (rank-2).
        let out = z
            .unpartition()
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(out))
    }

    /// Coalesced device-to-device GEMV reusing a pre-allocated output buffer.
    ///
    /// Analogous to `forward_gemv_d2d_into` but with the coalesced access
    /// pattern. `out` must hold at least `n` f32 elements. Returns the filled
    /// tensor as an `Arc` for scratch-pool reuse.
    ///
    /// K_pad must be divisible by BK_GEMV_COALESCED (128).
    pub fn forward_gemv_coalesced_d2d_into(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        out: Tensor<f32>,
        n: usize,
        k_pad: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        // See forward_gemv_coalesced_d2d: the kernel's BK falls back to
        // 128 for k_pad not divisible by 512.
        let bk = if k_pad.is_multiple_of(512) {
            512usize
        } else {
            128usize
        };
        debug_assert!(
            k_pad.is_multiple_of(bk),
            "k_pad={k_pad} must be divisible by bk={bk}"
        );
        let stream = &self.stream;
        gemv_site_trace("shared_into", n, k_pad);

        let z = out
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([1]);

        // BK=512 when the shape allows; fall back to 128 for small-k shapes.
        let bk = if k_pad.is_multiple_of(512) {
            512usize
        } else {
            128
        };
        let generics = vec![bk.to_string(), k_pad.to_string()];

        // Use async_on (not sync_on) so this call is CUDA graph capture-compatible.
        // sync_on acquires a non-reentrant DeviceOp execution lock that rejects
        // re-entry during capture; async_on launches the kernel without the lock.
        // Ordering is maintained because all ops share the same stream.
        let (z, _a, _b) = unsafe {
            kernels::cutile_gemv_coalesced(z, Arc::clone(a), Arc::clone(b))
                .generics(generics)
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        let out = z
            .unpartition()
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(out))
    }

    /// Non-blocking coalesced GEMV reusing a pre-allocated output buffer.
    ///
    /// Enqueues the coalesced GEMV kernel and returns without synchronising.
    /// The caller MUST call `sync_stream()` before reading the result on the CPU.
    /// GPU operations on the same stream are correctly ordered.
    ///
    /// # Safety
    ///
    /// The returned tensor is written asynchronously. Do not read it on the CPU
    /// until `sync_stream()` has been called.
    /// The coalesced m=1 GEMV with PER-K_PAD CALL SITES. The cutile
    /// JIT's `LaunchSite` probe holds ONE resolution per source-level
    /// call site: a single site serving many k_pads (every f32 weight
    /// through one wrapper) THRASHES -- a recompile on every shape
    /// change, and a recompile mid-CUDA-graph-capture switches the
    /// thread's current context, which `cuCtxSetCurrent` rejects during
    /// stream capture (DriverError 1). One match arm per common k_pad
    /// gives each shape its own site: steady-state probe hits, no
    /// recompiles, capture-legal. `a` [1, k_pad], `b` [n, k_pad],
    /// `out` [n]; returns the written [n] tensor.
    pub fn gemv_coalesced_into_sited(
        stream: &Arc<Stream>,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        out: Tensor<f32>,
        n: usize,
        k_pad: usize,
    ) -> Result<Tensor<f32>> {
        let z = out
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([1]);
        gemv_site_trace("sited", n, k_pad);
        macro_rules! gemv_site {
            ($kp:literal, $bk:literal) => {
                unsafe {
                    kernels::cutile_gemv_coalesced(z, Arc::clone(a), Arc::clone(b))
                        .generics(vec![$bk.to_string(), $kp.to_string()])
                        .async_on(stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                }
            };
        }
        let (z, _a, _b) = match k_pad {
            128 => gemv_site!(128, 128),
            256 => gemv_site!(256, 128),
            512 => gemv_site!(512, 512),
            1024 => gemv_site!(1024, 512),
            2048 => gemv_site!(2048, 512),
            4096 => gemv_site!(4096, 512),
            8192 => gemv_site!(8192, 512),
            16384 => gemv_site!(16384, 512),
            32768 => gemv_site!(32768, 512),
            _ => {
                // generic fallback (a distinct site per exotic shape is
                // not worth the arms; a capture over these thrashes and
                // fails -- the engine's graph eligibility excludes them)
                let bk = if k_pad.is_multiple_of(512) {
                    512usize
                } else {
                    128usize
                };
                unsafe {
                    kernels::cutile_gemv_coalesced(z, Arc::clone(a), Arc::clone(b))
                        .generics(vec![bk.to_string(), k_pad.to_string()])
                        .async_on(stream)
                        .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
                }
            }
        };
        let flat = z
            .unpartition()
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(flat)
    }

    /// The allocating twin of [`Self::gemv_coalesced_into_sited`]: eager-only
    /// (a fresh output allocation + a stream sync, mirroring
    /// `forward_gemv_coalesced_d2d`'s contract), but the launch goes through
    /// the PER-K_PAD SITED route so an eager step with alternating shapes
    /// stops paying the shared-site LaunchSite probe miss (L1 cache path)
    /// per call. Same kernel, same generics: bit-identical to
    /// `forward_gemv_coalesced_d2d`.
    pub fn gemv_coalesced_sited_alloc(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        n: usize,
        k_pad: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        let stream = &self.stream;
        let out = api::zeros::<f32>(&[n])
            .sync_on(stream)
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        let flat = Self::gemv_coalesced_into_sited(stream, a, b, out, n, k_pad)?;
        stream
            .synchronize()
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(flat))
    }

    pub unsafe fn submit_gemv_coalesced_d2d_into(
        &self,
        a: &Arc<Tensor<f32>>,
        b: &Arc<Tensor<f32>>,
        out: Tensor<f32>,
        n: usize,
        k_pad: usize,
    ) -> Result<Arc<Tensor<f32>>> {
        debug_assert!(
            k_pad.is_multiple_of(BK_GEMV_COALESCED),
            "k_pad={k_pad} must be divisible by BK_GEMV_COALESCED={BK_GEMV_COALESCED}"
        );
        let stream = &self.stream;
        gemv_site_trace("shared_submit", n, k_pad);

        let z = out
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
            .partition([1]);

        // BK=512 when the shape allows; fall back to 128 for small-k shapes.
        let bk = if k_pad.is_multiple_of(512) {
            512usize
        } else {
            128
        };
        let generics = vec![bk.to_string(), k_pad.to_string()];

        let (z, _a, _b) = unsafe {
            kernels::cutile_gemv_coalesced(z, Arc::clone(a), Arc::clone(b))
                .generics(generics)
                .async_on(stream)
                .map_err(|e| KernelError::InvalidConfig(e.to_string()))?
        };

        let flat = z
            .unpartition()
            .reshape(&[n])
            .map_err(|e| KernelError::InvalidConfig(e.to_string()))?;
        Ok(Arc::new(flat))
    }
}
