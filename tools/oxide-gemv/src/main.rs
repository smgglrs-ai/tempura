/*
 * oxide-gemv: Hand-optimized Q2_0 decode GEMV kernel compiled with rustc-codegen-cuda.
 *
 * Build:  cargo oxide build --manifest-path tools/oxide-gemv/Cargo.toml
 * The compiled binary embeds PTX in the `.oxart` ELF section.
 * The tempura-kernels build.rs extracts that PTX and writes it to OUT_DIR.
 *
 * Q2_0 packed format (UPSTREAM ggml layout, the Bonsai 2 format; 5 u32 per
 * block, 64 elements per block):
 *   u32[0]    = f32 bits of block scale (f16 -> f32 at upload time)
 *   u32[1..5] = 4 u32 words of 2-bit weights (16 elements per word -- the
 *               raw on-disk qs bytes read as little-endian u32 words)
 *   dequant:  q_raw = ((word >> (bit_pair*2)) & 3)
 *             weight = (q_raw as i32 - 1) as f32 * scale
 *             values: {-1, 0, 1, 2} x scale
 *
 * Optimizations over the scalar baseline:
 *   1. Shared memory staging for x: all WARPS_PER_BLOCK warps in a block
 *      compute different output neurons but read the SAME activation x.
 *      Staging x once into shared memory (K global reads total per block,
 *      vs K x WARPS_PER_BLOCK without smem) reduces global memory pressure.
 *   2. Float4-vectorized global loads: x is staged via F32x4 128-bit wide
 *      loads (LDG.E.128), coalescing 4 f32 per transaction per thread.
 *      k = k_blocks * 64 is always divisible by 4, so no tail handling needed.
 *   3. Two-output-per-warp: each 32-lane warp computes two adjacent output
 *      neurons. Lanes 0-15 handle n_out_0, lanes 16-31 handle n_out_1.
 *      Both halves share the same smem-staged x[], doubling arithmetic
 *      intensity for the same memory bandwidth. Grid halves to
 *      ceil(N / (2 * WARPS_PER_BLOCK)) blocks.
 *
 * `q2_0_gemv_rows` (prefill): the same two-output-per-warp structure with an
 *      outer row loop -- computes out[r*N + n] for every activation row
 *      r in 0..M. x is read straight from GLOBAL memory (no smem staging:
 *      the [M, K] activation does not fit the 48KB default dynamic smem at
 *      prefill shapes, and it is L2-resident anyway -- every neuron program
 *      reads the same rows). Per-row numerics are IDENTICAL to the decode
 *      kernel (same per-lane element set, same 16-lane butterfly), so
 *      prefill rows are bit-identical to decode rows.
 */

use cuda_core::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::vector::F32x4;
use cuda_device::{kernel, thread, warp, DisjointSlice, DynamicSharedArray};
use cuda_host::cuda_module;

const WARPS_PER_BLOCK: u32 = 4;
const BLOCK_DIM: u32 = WARPS_PER_BLOCK * 32; // 128 threads per block

#[cuda_module]
mod kernels {
    use super::*;

    /// Q2_0 GEMV for M=1 decode: out[N] = dequant(packed[N, K_BLOCKS, 5]) x x[K].
    ///
    /// Grid:  (ceil(N / (2 * WARPS_PER_BLOCK)),) blocks -- each warp owns TWO output neurons.
    /// Block: (WARPS_PER_BLOCK * 32,) threads.
    ///
    /// Dynamic shared memory: k * sizeof(f32) bytes per block.
    /// Set shared_mem_bytes = k_blocks * 64 * 4 in LaunchConfig.
    ///
    /// Parameters:
    ///   out    -- output f32 slice [N] (DisjointSlice -- aliasing-free)
    ///   x      -- activation f32 slice [K = K_BLOCKS * 64]
    ///   packed -- Q2_0 packed u32 slice [N * K_BLOCKS * 5]
    ///   n      -- number of output neurons
    ///   k_blocks -- number of Q2_0 blocks per output row (K = k_blocks * 64)
    #[kernel]
    pub fn q2_0_gemv_decode(
        mut out: DisjointSlice<f32>,
        x: &[f32],
        packed: &[u32],
        n: u32,
        k_blocks: u32,
    ) {
        let tid = thread::threadIdx_x();
        let bid = thread::blockIdx_x();
        let warp_id = tid / 32;
        let lane = tid % 32;
        let k = k_blocks * 64;

        // Phase 1: All BLOCK_DIM threads cooperatively stage x from global
        // memory into shared memory using 128-bit vectorized loads (F32x4).
        //
        // k is always divisible by 4 (k = k_blocks * 64, 64/4 = 16).
        //
        // Using raw *const F32x4 and *mut F32x4 pointers ensures the load
        // and store are NOT decomposed into lanes before use, which is the
        // condition for the compiler to emit LDG.E.128 + STS.E.128 (128-bit
        // wide transactions) rather than four scalar accesses.
        let smem: *mut f32 = DynamicSharedArray::<f32>::get();
        unsafe {
            let x_v4 = x.as_ptr() as *const F32x4;
            let smem_v4 = smem as *mut F32x4;
            let num_v4 = k / 4;
            let mut vi = tid;
            while vi < num_v4 {
                *smem_v4.add(vi as usize) = *x_v4.add(vi as usize);
                vi += BLOCK_DIM;
            }
        }

        // Barrier: all threads must finish writing smem before any warp reads.
        thread::sync_threads();

        // Two-output-per-warp split.
        let my_half = lane / 16; // 0 = lower half -> n_out_0, 1 = upper half -> n_out_1
        let my_lane = lane % 16; // 0-15 within half (= bit_pair position within each word)

        let n_out_0 = (bid * WARPS_PER_BLOCK + warp_id) * 2;
        let n_out_1 = n_out_0 + 1;

        // Threads beyond the last warp slot participated in smem staging
        // but have no output to produce.
        if n_out_0 >= n {
            return;
        }

        let my_n_out = if my_half == 0 { n_out_0 } else { n_out_1 };
        // Masks and base-lane for masked shuffles within each 16-lane half.
        let half_mask = if my_half == 0 {
            0x0000_FFFF_u32
        } else {
            0xFFFF_0000_u32
        };
        let half_base_lane = if my_half == 0 { 0_u32 } else { 16_u32 };

        // Phase 2: Each half-warp accumulates one output neuron.
        // Block-at-a-time loop; 16 lanes cover all 64 elements per block:
        //   my_lane selects bit_pair (0-15), word_idx iterates 0..4 for the
        //   4 packed u32 words -> 4 elements per lane per block.
        let mut acc = 0.0_f32;
        let mut blk = 0u32;
        while blk < k_blocks {
            let base = (my_n_out * k_blocks + blk) * 5;

            // Scale broadcast: my_lane==0 of each half loads, all half-lanes receive.
            let scale_raw = if my_lane == 0 {
                packed[base as usize]
            } else {
                0
            };
            let scale = f32::from_bits(warp::shuffle_sync(half_mask, scale_raw, half_base_lane));

            // Inner loop over the 4 packed words; each lane extracts bit_pair = my_lane.
            let mut word_idx = 0u32;
            while word_idx < 4 {
                let w = packed[(base + 1 + word_idx) as usize];
                let q_raw = (w >> (my_lane * 2)) & 3;
                let q_f = (q_raw as i32 - 1) as f32;
                let elem = blk * 64 + word_idx * 16 + my_lane;
                let xv = unsafe { *smem.add(elem as usize) };
                acc += q_f * scale * xv;
                word_idx += 1;
            }
            blk += 1;
        }

        // Masked 16-lane butterfly reduce within each half.
        acc += warp::shuffle_xor_f32_sync(half_mask, acc, 8);
        acc += warp::shuffle_xor_f32_sync(half_mask, acc, 4);
        acc += warp::shuffle_xor_f32_sync(half_mask, acc, 2);
        acc += warp::shuffle_xor_f32_sync(half_mask, acc, 1);

        // my_lane==0 of each half writes; guard n_out_1 for odd N.
        if my_lane == 0 && my_n_out < n {
            unsafe {
                *out.get_unchecked_mut(my_n_out as usize) = acc;
            }
        }
    }

    /// Q2_0 GEMV for prefill (M rows): out[r*N + n] = dot(packed[n], x[r]).
    ///
    /// Same two-output-per-warp structure and per-row numerics as
    /// `q2_0_gemv_decode` (bit-identical per row), with the row loop inside
    /// the kernel so the packed weights stay hot in L1/L2 across rows.
    ///
    /// x is read from GLOBAL memory (no smem): the [M, K] activation does
    /// not fit the default 48KB dynamic smem at prefill shapes, and it is
    /// L2-resident (every neuron program reads the same rows). `x_stride`
    /// is the row pitch of x in f32 elements (>= K; padded tails contribute
    /// exact zeros).
    ///
    /// Grid:  (ceil(N / (2 * WARPS_PER_BLOCK)),) blocks.
    /// Block: (WARPS_PER_BLOCK * 32,) threads. No dynamic shared memory.
    ///
    /// Parameters:
    ///   out      -- output f32 slice [M * N] (row-major: out[r*N + n])
    ///   x        -- activation f32 slice, row r at x[r*x_stride .. r*x_stride + K]
    ///   packed   -- Q2_0 packed u32 slice [N * K_BLOCKS * 5]
    ///   n, k_blocks, m, x_stride
    #[kernel]
    pub fn q2_0_gemv_rows(
        mut out: DisjointSlice<f32>,
        x: &[f32],
        packed: &[u32],
        n: u32,
        k_blocks: u32,
        m: u32,
        x_stride: u32,
    ) {
        let tid = thread::threadIdx_x();
        let bid = thread::blockIdx_x();
        let warp_id = tid / 32;
        let lane = tid % 32;

        let my_half = lane / 16;
        let my_lane = lane % 16;

        let n_out_0 = (bid * WARPS_PER_BLOCK + warp_id) * 2;
        if n_out_0 >= n {
            return;
        }
        let my_n_out = if my_half == 0 { n_out_0 } else { n_out_0 + 1 };
        let half_mask = if my_half == 0 {
            0x0000_FFFF_u32
        } else {
            0xFFFF_0000_u32
        };
        let half_base_lane = if my_half == 0 { 0_u32 } else { 16_u32 };

        let mut row = 0u32;
        while row < m {
            let x_row = (row * x_stride) as usize;
            let mut acc = 0.0_f32;
            let mut blk = 0u32;
            while blk < k_blocks {
                let base = (my_n_out * k_blocks + blk) * 5;
                let scale_raw = if my_lane == 0 {
                    packed[base as usize]
                } else {
                    0
                };
                let scale =
                    f32::from_bits(warp::shuffle_sync(half_mask, scale_raw, half_base_lane));

                let mut word_idx = 0u32;
                while word_idx < 4 {
                    let w = packed[(base + 1 + word_idx) as usize];
                    let q_raw = (w >> (my_lane * 2)) & 3;
                    let q_f = (q_raw as i32 - 1) as f32;
                    let elem = blk * 64 + word_idx * 16 + my_lane;
                    let xv = unsafe { *x.as_ptr().add(x_row + elem as usize) };
                    acc += q_f * scale * xv;
                    word_idx += 1;
                }
                blk += 1;
            }

            acc += warp::shuffle_xor_f32_sync(half_mask, acc, 8);
            acc += warp::shuffle_xor_f32_sync(half_mask, acc, 4);
            acc += warp::shuffle_xor_f32_sync(half_mask, acc, 2);
            acc += warp::shuffle_xor_f32_sync(half_mask, acc, 1);

            if my_lane == 0 && my_n_out < n {
                unsafe {
                    *out.get_unchecked_mut((row * n + my_n_out) as usize) = acc;
                }
            }
            row += 1;
        }
    }
}

// -- Host-side correctness test ------------------------------------------------

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.default_stream();

    // Small problem: N=64 outputs, K_BLOCKS=3 (K=192).
    let n: usize = 64;
    let k_blocks: usize = 3;
    let k = k_blocks * 64;

    // Deterministic LCG random data (uniform data cannot catch layout bugs).
    let mut rng_state: u64 = 0x243F_6A88_85A3_08D3;
    let mut next_u32 = move || {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng_state >> 33) as u32
    };

    let x_host: Vec<f32> = (0..k)
        .map(|_| (next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0)
        .collect();

    // Random packed weights: random f32 scales (f32-exact by construction),
    // random 2-bit code words.
    let packed_u32s = n * k_blocks * 5;
    let mut packed_host = vec![0u32; packed_u32s];
    let mut expected = vec![0.0f32; n];
    for row in 0..n {
        for blk in 0..k_blocks {
            let base = (row * k_blocks + blk) * 5;
            let scale = (next_u32() as f32 / u32::MAX as f32) * 0.2 - 0.1;
            packed_host[base] = scale.to_bits();
            for w in 0..4usize {
                let word = next_u32();
                packed_host[base + 1 + w] = word;
                for bit_pair in 0..16usize {
                    let q = ((word >> (bit_pair * 2)) & 3) as i32 - 1;
                    expected[row] += q as f32 * scale * x_host[blk * 64 + w * 16 + bit_pair];
                }
            }
        }
    }

    let x_dev = DeviceBuffer::from_host(&stream, &x_host).expect("upload x");
    let mut p_dev = DeviceBuffer::from_host(&stream, &packed_host).expect("upload packed");
    let mut out_dev = DeviceBuffer::<f32>::zeroed(&stream, n).expect("alloc out");

    // Load the module (PTX embedded via #[cuda_module]).
    let module = kernels::load(&ctx).expect("load oxide module");

    // Grid: ceil(N / (2 * WARPS_PER_BLOCK)) blocks (two outputs per warp);
    // block: WARPS_PER_BLOCK*32 threads.
    // Dynamic shared memory: k * 4 bytes to stage the activation tensor.
    let wpb = WARPS_PER_BLOCK as usize;
    let grid_x = (n + 2 * wpb - 1) / (2 * wpb);
    let shared_mem_bytes = (k * std::mem::size_of::<f32>()) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid_x as u32, 1, 1),
        block_dim: (BLOCK_DIM, 1, 1),
        shared_mem_bytes,
    };

    // Test 1: random data vs the CPU f32 reference (tight band; the kernel's
    // accumulation order differs from the sequential reference).
    unsafe {
        module.q2_0_gemv_decode(
            stream.as_ref(),
            cfg,
            &mut out_dev,
            &x_dev,
            &p_dev,
            n as u32,
            k_blocks as u32,
        )
    }
    .expect("kernel launch");

    let result = out_dev.to_host_vec(&stream).expect("download");
    let band = 1e-4 * expected.iter().fold(0.0f32, |a, v| a + v.abs()) + 1e-5;
    let mut max_ratio = 0.0_f32;
    for (got, exp) in result.iter().zip(expected.iter()) {
        let err = (got - exp).abs();
        max_ratio = max_ratio.max(err / (band + 1e-30));
        assert!(
            err <= band,
            "oxide-gemv test 1 FAILED: got {got}, expected {exp}"
        );
    }
    println!(
        "oxide-gemv test 1 (random data vs CPU f32 ref): PASSED (max err/band ratio {max_ratio:.3})"
    );

    // Test 2: q=2 -> dequant = scale = 1.0; sum = k.
    // q=2 -> bit pattern 0b10 -> word = 0xAAAAAAAA.
    for row in 0..n {
        for blk in 0..k_blocks {
            let base = (row * k_blocks + blk) * 5;
            packed_host[base] = 1.0_f32.to_bits();
            for w in 0..4usize {
                packed_host[base + 1 + w] = 0xAAAAAAAA_u32;
            }
        }
    }
    p_dev
        .copy_from_host(&stream, &packed_host)
        .expect("re-upload");
    // Re-zero output: copy from a host zeroed buffer.
    let zeros = vec![0.0_f32; n];
    out_dev.copy_from_host(&stream, &zeros).expect("zero out");

    unsafe {
        module.q2_0_gemv_decode(
            stream.as_ref(),
            cfg,
            &mut out_dev,
            &x_dev,
            &p_dev,
            n as u32,
            k_blocks as u32,
        )
    }
    .expect("kernel launch 2");

    let result2 = out_dev.to_host_vec(&stream).expect("download 2");
    let x_sum: f32 = x_host.iter().sum();
    let max_err2 = result2
        .iter()
        .map(|v| (v - x_sum).abs())
        .fold(0.0_f32, f32::max);
    if max_err2 < 1e-2 {
        println!("oxide-gemv test 2 (q=2->1.0): PASSED (expected={x_sum}, max_err={max_err2:.2e})");
    } else {
        eprintln!("oxide-gemv test 2 FAILED (expected={x_sum}, max_err={max_err2:.4})");
        std::process::exit(1);
    }

    // Test 3: q2_0_gemv_rows (prefill kernel) -- random rows vs the same CPU
    // reference, plus per-row bit-identity vs the decode kernel. The rows are
    // stored with a PADDED stride (k + 8, zero tail) to exercise x_stride.
    let m: usize = 7;
    let x_stride: usize = k + 8;
    let mut x_rows: Vec<f32> = vec![0.0f32; m * x_stride];
    let mut row_expected = vec![0.0f32; m * n];
    for r in 0..m {
        for e in 0..k {
            x_rows[r * x_stride + e] = (next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0;
        }
        for row in 0..n {
            for blk in 0..k_blocks {
                let base = (row * k_blocks + blk) * 5;
                let scale = f32::from_bits(packed_host[base]);
                for w in 0..4usize {
                    let word = packed_host[base + 1 + w];
                    for bit_pair in 0..16usize {
                        let q = ((word >> (bit_pair * 2)) & 3) as i32 - 1;
                        row_expected[r * n + row] +=
                            q as f32 * scale * x_rows[r * x_stride + blk * 64 + w * 16 + bit_pair];
                    }
                }
            }
        }
    }
    let x_rows_dev = DeviceBuffer::from_host(&stream, &x_rows).expect("upload x_rows");
    let mut out_rows_dev = DeviceBuffer::<f32>::zeroed(&stream, m * n).expect("alloc out rows");
    let cfg_rows = LaunchConfig {
        grid_dim: (grid_x as u32, 1, 1),
        block_dim: (BLOCK_DIM, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        module.q2_0_gemv_rows(
            stream.as_ref(),
            cfg_rows,
            &mut out_rows_dev,
            &x_rows_dev,
            &p_dev,
            n as u32,
            k_blocks as u32,
            m as u32,
            x_stride as u32,
        )
    }
    .expect("kernel launch rows");
    let result3 = out_rows_dev.to_host_vec(&stream).expect("download rows");
    let band3 = 1e-4 * row_expected.iter().fold(0.0f32, |a, v| a + v.abs()) + 1e-5;
    let max_err3 = result3
        .iter()
        .zip(row_expected.iter())
        .map(|(g, e)| (g - e).abs())
        .fold(0.0_f32, f32::max);
    if max_err3 <= band3 {
        println!(
            "oxide-gemv test 3 (rows kernel, {m} random rows vs CPU ref): PASSED (max_err={max_err3:.2e}, band={band3:.2e})"
        );
    } else {
        eprintln!("oxide-gemv test 3 FAILED (max_err={max_err3:.4}, band={band3:.4})");
        std::process::exit(1);
    }

    // Test 4: per-row BIT-IDENTITY of the rows kernel vs the decode kernel:
    // feed row r through q2_0_gemv_decode and compare bits.
    let mut mismatch = 0usize;
    for r in 0..m {
        let x_one: Vec<f32> = x_rows[r * x_stride..r * x_stride + k].to_vec();
        let x_one_dev = DeviceBuffer::from_host(&stream, &x_one).expect("upload x_one");
        let mut out_one = DeviceBuffer::<f32>::zeroed(&stream, n).expect("alloc out one");
        unsafe {
            module.q2_0_gemv_decode(
                stream.as_ref(),
                cfg,
                &mut out_one,
                &x_one_dev,
                &p_dev,
                n as u32,
                k_blocks as u32,
            )
        }
        .expect("kernel launch decode-vs-rows");
        let dec = out_one.to_host_vec(&stream).expect("download dec");
        for i in 0..n {
            if dec[i].to_bits() != result3[r * n + i].to_bits() {
                mismatch += 1;
            }
        }
    }
    if mismatch == 0 {
        println!("oxide-gemv test 4 (rows kernel bit-identical to decode kernel): PASSED");
    } else {
        eprintln!("oxide-gemv test 4 FAILED ({mismatch} bit mismatches)");
        std::process::exit(1);
    }

    println!("oxide-gemv: all tests PASSED");
}
