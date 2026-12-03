/*
 * oxide-gemv-q6k: Hand-optimized Q6_K decode GEMV kernel via rustc-codegen-cuda.
 *
 * Build:  cargo oxide build --manifest-path tools/oxide-gemv-q6k/Cargo.toml
 * The compiled binary embeds PTX in the `.oxart` ELF section.
 * The tempura-kernels build.rs extracts that PTX and writes it to OUT_DIR.
 *
 * Q6_K packed GPU format (53 u32 per block, 256 elements per block):
 *   u32[0]      = f32 bits of d (super-scale, f16 -> f32 at upload)
 *   u32[1..5]   = 4 u32s: 16 group scales as bias-128 u8 (4 per u32)
 *                 stored_byte = (scale_i8 + 128) as u8; decode: byte as f32 - 128.0
 *   u32[5..37]  = 32 u32s: ql[0..128] in native GGUF order (4 u8 per u32)
 *   u32[37..53] = 16 u32s: qh[0..64] in native GGUF order (4 u8 per u32)
 *
 * Dequant for element `within` in a block:
 *   half = within/128, sub = (within%128)/32, l = within%32, group = within/16
 *   sc_byte = (packed[base+1+group/4] >> ((group%4)*8)) & 0xFF; sc = sc_byte - 128.0
 *   ql_byte_idx = half*64 + l + (sub%2)*32
 *   ql_byte = (packed[base+5+ql_byte_idx/4] >> ((ql_byte_idx%4)*8)) & 0xFF
 *   lo = (ql_byte >> ((sub/2)*4)) & 0xF
 *   qh_byte_idx = half*32 + l
 *   qh_byte = (packed[base+37+qh_byte_idx/4] >> ((qh_byte_idx%4)*8)) & 0xFF
 *   hi = (qh_byte >> (sub*2)) & 0x3
 *   q6 = lo | (hi<<4); weight = d * sc * (q6 as f32 - 32.0)
 *
 * v2 optimization: shfl d broadcast + 8 unrolled steps + cached ql/qh loads.
 *   For step s (0..7): half = s/4, sub = s%4, l = lane (always lane in a warp).
 *   Cached ql words per half: ql_a[lane] (steps 0,2), ql_b[lane+32] (steps 1,3),
 *                              ql_c[lane+64] (steps 4,6), ql_d[lane+96] (steps 5,7).
 *   Cached qh words: qh_0[lane] (steps 0-3), qh_1[lane+32] (steps 4-7).
 *   Scale words: sc_01 (groups 0-3, steps 0-1), sc_23 (4-7, steps 2-3),
 *                sc_45 (8-11, steps 4-5), sc_67 (12-15, steps 6-7).
 */

use cuda_device::{DisjointSlice, DynamicSharedArray, SharedArray, kernel, launch_bounds, launch_contract, thread, verify, warp};
use cuda_host::cuda_module;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_core::LaunchConfig;
use cuda_core::LaunchConfig1D;
use cuda_core::LaunchConfig2D;

const WARPS_PER_BLOCK: u32 = 4;
const WARPS_PER_BLOCK_KPAR: u32 = 8;

#[cuda_module]
mod kernels {
    use super::*;

    /// Q6_K GEMV for M=1 decode: out[N] = dequant(packed[N, K_BLOCKS, 53]) x x[K].
    ///
    /// Grid:  (ceil(N / WARPS_PER_BLOCK),) blocks -- each warp owns one output neuron.
    /// Block: (WARPS_PER_BLOCK * 32,) threads.
    ///
    /// Fallback kernel: per-element stride-32 loop with native ql+qh dequant.
    #[kernel]
    pub fn q6k_gemv_dp4a_base(
        mut out: DisjointSlice<f32>,
        x: &[f32],
        packed: &[u32],
        n: u32,
        k_blocks: u32,
    ) {
        let tid     = thread::threadIdx_x();
        let bid     = thread::blockIdx_x();
        let warp_id = tid / 32;
        let lane    = tid % 32;
        let n_out   = bid * WARPS_PER_BLOCK + warp_id;

        if n_out >= n {
            return;
        }

        let mut acc = 0.0_f32;
        let k = k_blocks * 256;

        let mut elem = lane;
        while elem < k {
            let blk    = elem / 256;
            let within = elem % 256;

            let base = (n_out * k_blocks + blk) * 53;

            let d = f32::from_bits(packed[base as usize]);

            let half  = within / 128;
            let sub   = (within % 128) / 32;
            let l     = within % 32;
            let group = within / 16;

            let sc_byte = (packed[(base + 1 + group / 4) as usize] >> ((group % 4) * 8)) & 0xFF;
            let sc = sc_byte as f32 - 128.0;

            let ql_byte_idx = half * 64 + l + (sub % 2) * 32;
            let ql_u32 = packed[(base + 5 + ql_byte_idx / 4) as usize];
            let ql_byte = (ql_u32 >> ((ql_byte_idx % 4) * 8)) & 0xFF;
            let lo = (ql_byte >> ((sub / 2) * 4)) & 0xF;

            let qh_byte_idx = half * 32 + l;
            let qh_u32 = packed[(base + 37 + qh_byte_idx / 4) as usize];
            let qh_byte = (qh_u32 >> ((qh_byte_idx % 4) * 8)) & 0xFF;
            let hi = (qh_byte >> (sub * 2)) & 0x3;

            let q6 = lo | (hi << 4);
            let w = d * sc * (q6 as f32 - 32.0);

            acc += w * x[elem as usize];

            elem += 32;
        }

        acc = warp::reduce_sum_f32(acc);
        if lane == 0 {
            unsafe {
                *out.get_unchecked_mut(n_out as usize) = acc;
            }
        }
    }

    /// Q6_K GEMV v2: shfl d broadcast + 8 unrolled steps with cached ql/qh loads.
    ///
    /// Optimization over v1:
    ///   - d: loaded once by lane 0 per block, broadcast via shfl.
    ///   - 8 steps per block fully unrolled (better ILP).
    ///   - ql/qh cached: 6 word loads per block (steps 0&2 share ql_a, 1&3 share ql_b,
    ///     0-3 share qh_0; same pattern for half=1 with ql_c, ql_d, qh_1).
    ///   - scale: 4 word loads per block (sc_01 covers groups 0-3, etc.)
    ///   - coalesced: 32 lanes access 8 consecutive u32s for each ql/qh section.
    #[kernel]
    pub fn q6k_gemv_dp4a(
        mut out: DisjointSlice<f32>,
        x: &[f32],
        packed: &[u32],
        n: u32,
        k_blocks: u32,
    ) {
        let tid     = thread::threadIdx_x();
        let bid     = thread::blockIdx_x();
        let warp_id = tid / 32;
        let lane    = tid % 32;
        let n_out   = bid * WARPS_PER_BLOCK + warp_id;

        if n_out >= n {
            return;
        }

        let mut acc = 0.0_f32;

        let mut blk = 0u32;
        while blk < k_blocks {
            let base = (n_out * k_blocks + blk) * 53;

            // d: lane 0 loads once, broadcast to all 32 lanes via shfl.
            let d_raw = if lane == 0 { packed[base as usize] } else { 0 };
            let d = f32::from_bits(warp::shuffle(d_raw, 0));

            // Scale words (groups 0-3, 4-7, 8-11, 12-15).
            let sc_01 = packed[(base + 1) as usize];
            let sc_23 = packed[(base + 2) as usize];
            let sc_45 = packed[(base + 3) as usize];
            let sc_67 = packed[(base + 4) as usize];

            // Per-lane byte position: (lane%4)*8 selects the byte within each u32.
            let byte_shift = (lane % 4) * 8;

            // Cache ql and qh per lane (6 loads, shared across pairs of steps):
            // ql_a = ql[lane]:    u32[5 + lane/4], steps 0 (lo) and 2 (hi)
            // ql_b = ql[lane+32]: u32[13 + lane/4], steps 1 (lo) and 3 (hi)
            // qh_0 = qh[lane]:    u32[37 + lane/4], steps 0..3
            // ql_c = ql[lane+64]: u32[21 + lane/4], steps 4 (lo) and 6 (hi)
            // ql_d = ql[lane+96]: u32[29 + lane/4], steps 5 (lo) and 7 (hi)
            // qh_1 = qh[lane+32]: u32[45 + lane/4], steps 4..7
            let ql_a = (packed[(base + 5  + lane / 4) as usize] >> byte_shift) & 0xFF;
            let ql_b = (packed[(base + 13 + lane / 4) as usize] >> byte_shift) & 0xFF;
            let qh_0 = (packed[(base + 37 + lane / 4) as usize] >> byte_shift) & 0xFF;
            let ql_c = (packed[(base + 21 + lane / 4) as usize] >> byte_shift) & 0xFF;
            let ql_d = (packed[(base + 29 + lane / 4) as usize] >> byte_shift) & 0xFF;
            let qh_1 = (packed[(base + 45 + lane / 4) as usize] >> byte_shift) & 0xFF;

            // step 0: half=0, sub=0, within=lane, group=lane/16 (0 or 1)
            {
                let within = lane;
                let group = within / 16;
                let sc_byte = (sc_01 >> (group * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = ql_a & 0xF;
                let hi = qh_0 & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 1: half=0, sub=1, within=32+lane, group=(32+lane)/16 (2 or 3)
            {
                let within = 32 + lane;
                let group = within / 16;
                let sc_byte = (sc_01 >> (group * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = ql_b & 0xF;
                let hi = (qh_0 >> 2) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 2: half=0, sub=2, within=64+lane, group=(64+lane)/16 (4 or 5)
            {
                let within = 64 + lane;
                let group = within / 16;
                let sc_byte = (sc_23 >> ((group - 4) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = (ql_a >> 4) & 0xF;
                let hi = (qh_0 >> 4) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 3: half=0, sub=3, within=96+lane, group=(96+lane)/16 (6 or 7)
            {
                let within = 96 + lane;
                let group = within / 16;
                let sc_byte = (sc_23 >> ((group - 4) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = (ql_b >> 4) & 0xF;
                let hi = (qh_0 >> 6) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 4: half=1, sub=0, within=128+lane, group=(128+lane)/16 (8 or 9)
            {
                let within = 128 + lane;
                let group = within / 16;
                let sc_byte = (sc_45 >> ((group - 8) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = ql_c & 0xF;
                let hi = qh_1 & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 5: half=1, sub=1, within=160+lane, group=(160+lane)/16 (10 or 11)
            {
                let within = 160 + lane;
                let group = within / 16;
                let sc_byte = (sc_45 >> ((group - 8) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = ql_d & 0xF;
                let hi = (qh_1 >> 2) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 6: half=1, sub=2, within=192+lane, group=(192+lane)/16 (12 or 13)
            {
                let within = 192 + lane;
                let group = within / 16;
                let sc_byte = (sc_67 >> ((group - 12) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = (ql_c >> 4) & 0xF;
                let hi = (qh_1 >> 4) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 7: half=1, sub=3, within=224+lane, group=(224+lane)/16 (14 or 15)
            {
                let within = 224 + lane;
                let group = within / 16;
                let sc_byte = (sc_67 >> ((group - 12) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = (ql_d >> 4) & 0xF;
                let hi = (qh_1 >> 6) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }

            blk += 1;
        }

        // Butterfly warp-reduce.
        acc = warp::reduce_sum_f32(acc);
        if lane == 0 {
            unsafe {
                *out.get_unchecked_mut(n_out as usize) = acc;
            }
        }
    }

    /// Q6_K GEMV v3 kpar: K-parallel -- 8 warps per block split the k_blocks dimension.
    ///
    /// Motivation: v2 uses 1 warp/output-row x 4 warps/block -> 24 warps/SM -> 37.5% occupancy.
    /// kpar uses 8 warps/block, one block per output row -> 64 warps/SM -> 100% occupancy.
    /// More outstanding memory requests improve DRAM throughput from ~32% to ~56%.
    ///
    /// Grid:  (N, 1, 1) -- one block per output neuron.
    /// Block: (WARPS_PER_BLOCK_KPAR * 32 = 256, 1, 1) threads.
    /// Smem:  WARPS_PER_BLOCK_KPAR * 4 = 32 bytes -- partial f32 sums, one per warp.
    ///
    /// Warp `w` handles k_blocks: w, w+8, w+16, ... (stride = WARPS_PER_BLOCK_KPAR).
    /// Inner block loop is the same 8-step unrolled ql+qh nibble unpack from v2.
    #[kernel]
    pub fn q6k_gemv_dp4a_kpar8(
        mut out: DisjointSlice<f32>,
        x: &[f32],
        packed: &[u32],
        n: u32,
        k_blocks: u32,
    ) {
        let tid     = thread::threadIdx_x();
        let row     = thread::blockIdx_x();
        let warp_id = tid / 32;
        let lane    = tid % 32;

        if row >= n {
            return;
        }

        let byte_shift = (lane % 4) * 8;
        let mut acc = 0.0_f32;

        // Each warp processes a stripe of k_blocks with stride WARPS_PER_BLOCK_KPAR.
        let mut blk = warp_id;
        while blk < k_blocks {
            let base = (row * k_blocks + blk) * 53;

            // d: lane 0 loads once, broadcast to all 32 lanes via shfl.
            let d_raw = if lane == 0 { packed[base as usize] } else { 0 };
            let d = f32::from_bits(warp::shuffle(d_raw, 0));

            // Scale words (groups 0-3, 4-7, 8-11, 12-15).
            let sc_01 = packed[(base + 1) as usize];
            let sc_23 = packed[(base + 2) as usize];
            let sc_45 = packed[(base + 3) as usize];
            let sc_67 = packed[(base + 4) as usize];

            // Cache ql and qh per lane -- same 6-load pattern as v2.
            let ql_a = (packed[(base + 5  + lane / 4) as usize] >> byte_shift) & 0xFF;
            let ql_b = (packed[(base + 13 + lane / 4) as usize] >> byte_shift) & 0xFF;
            let qh_0 = (packed[(base + 37 + lane / 4) as usize] >> byte_shift) & 0xFF;
            let ql_c = (packed[(base + 21 + lane / 4) as usize] >> byte_shift) & 0xFF;
            let ql_d = (packed[(base + 29 + lane / 4) as usize] >> byte_shift) & 0xFF;
            let qh_1 = (packed[(base + 45 + lane / 4) as usize] >> byte_shift) & 0xFF;

            // step 0: half=0, sub=0, within=lane, group=lane/16 (0 or 1)
            {
                let within = lane;
                let group = within / 16;
                let sc_byte = (sc_01 >> (group * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = ql_a & 0xF;
                let hi = qh_0 & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 1: half=0, sub=1, within=32+lane, group=(32+lane)/16 (2 or 3)
            {
                let within = 32 + lane;
                let group = within / 16;
                let sc_byte = (sc_01 >> (group * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = ql_b & 0xF;
                let hi = (qh_0 >> 2) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 2: half=0, sub=2, within=64+lane, group=(64+lane)/16 (4 or 5)
            {
                let within = 64 + lane;
                let group = within / 16;
                let sc_byte = (sc_23 >> ((group - 4) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = (ql_a >> 4) & 0xF;
                let hi = (qh_0 >> 4) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 3: half=0, sub=3, within=96+lane, group=(96+lane)/16 (6 or 7)
            {
                let within = 96 + lane;
                let group = within / 16;
                let sc_byte = (sc_23 >> ((group - 4) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = (ql_b >> 4) & 0xF;
                let hi = (qh_0 >> 6) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 4: half=1, sub=0, within=128+lane, group=(128+lane)/16 (8 or 9)
            {
                let within = 128 + lane;
                let group = within / 16;
                let sc_byte = (sc_45 >> ((group - 8) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = ql_c & 0xF;
                let hi = qh_1 & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 5: half=1, sub=1, within=160+lane, group=(160+lane)/16 (10 or 11)
            {
                let within = 160 + lane;
                let group = within / 16;
                let sc_byte = (sc_45 >> ((group - 8) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = ql_d & 0xF;
                let hi = (qh_1 >> 2) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 6: half=1, sub=2, within=192+lane, group=(192+lane)/16 (12 or 13)
            {
                let within = 192 + lane;
                let group = within / 16;
                let sc_byte = (sc_67 >> ((group - 12) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = (ql_c >> 4) & 0xF;
                let hi = (qh_1 >> 4) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }
            // step 7: half=1, sub=3, within=224+lane, group=(224+lane)/16 (14 or 15)
            {
                let within = 224 + lane;
                let group = within / 16;
                let sc_byte = (sc_67 >> ((group - 12) * 8)) & 0xFF;
                let sc = sc_byte as f32 - 128.0;
                let lo = (ql_d >> 4) & 0xF;
                let hi = (qh_1 >> 6) & 0x3;
                let q6 = lo | (hi << 4);
                acc += d * sc * (q6 as f32 - 32.0) * x[(blk * 256 + within) as usize];
            }

            blk += WARPS_PER_BLOCK_KPAR;
        }

        // Intra-warp butterfly reduce; lane 0 of each warp holds the partial sum.
        acc = warp::reduce_sum_f32(acc);

        // Cross-warp reduce: lane 0 of each warp writes to smem, warp 0 reduces.
        let smem: *mut f32 = DynamicSharedArray::<f32>::get();
        if lane == 0 {
            unsafe { *smem.add(warp_id as usize) = acc; }
        }
        thread::sync_threads();

        if warp_id == 0 {
            acc = if lane < WARPS_PER_BLOCK_KPAR {
                unsafe { *smem.add(lane as usize) }
            } else {
                0.0_f32
            };
            // XOR butterfly: 4 steps for WARPS_PER_BLOCK_KPAR=8 (power of 2).
            let mut delta = WARPS_PER_BLOCK_KPAR / 2;
            while delta >= 1 {
                acc += warp::shuffle_xor_f32(acc, delta);
                delta /= 2;
            }
            if lane == 0 {
                unsafe { *out.get_unchecked_mut(row as usize) = acc; }
            }
        }
    }

    /// Lean-verified port of the hand-written `q6k_gemv_sm120_kpar8_db` PTX
    /// kernel (kernels/src/q6k_gemv_v4_ptx.rs) -- the docs/status 2026-12-02d
    /// §4(b) scoped-atomics candidate: the cross-warp handoff (lane-0 smem
    /// partials + `.cta` release/acquire counter poll + thread-0 sequential
    /// sum) is expressed through ONE CTA barrier -- the provable form. The
    /// PTX's raw red.release.cta/ld.acquire.cta poll is NOT certifiable in
    /// the current Lean CFG model (the ordering is invisible to the
    /// exposed-shared-read analysis); see the handoff comment and
    /// docs/status for the boundary record.
    ///
    /// BIT-IDENTICAL to the PTX kernel by construction -- every per-element
    /// fp op and every reduction order is replicated exactly:
    /// - the 8 unrolled steps per block (step order, nibble/high-bit
    ///   selection, `f5 = d*sc; f5 = f5*v; fma(f5, x, acc)` via
    ///   `f32::mul_add` = fma.rn.f32),
    /// - the block order (blkA = warp_id, +16; block A then block A+8),
    /// - the 5-step full-warp xor butterfly,
    /// - the cross-warp handoff (lane-0 partials, thread-0 sequential sum
    ///   starting from +0.0; the ordering sync replaces the PTX's
    ///   release/acquire counter poll -- pure synchronization change),
    /// - the 53-u32 native GPU format (bias-128 scales, ql/qh layout).
    /// The register-exchange (Ra/Pa per lane + shuffles) is also replicated:
    /// lane l loads word l (round 1) and word 32+l for l<21 (round 2); every
    /// consumer gathers via warp shuffles with the PTX's exact masked
    /// indices. OMITTED from the PTX (numerics-neutral, perf-only): the
    /// L2 prefetches and the clamped dead loads on invalid block B (this
    /// port branch-skips B instead).
    ///
    /// Lean 4 verification:
    /// - `no_oob_idx(out, x, packed, PARTS, COUNTER)`: out[row] guarded by
    ///   `row < n <= out.len()`; x reads at `blk*256 + s*32 + lane` guarded
    ///   by `blk < k_blocks` with `x.len() >= k_blocks*256`; packed reads at
    ///   `(row*k_blocks + blk)*53 + {0..52}` guarded by `row < n`,
    ///   `blk < k_blocks` with `packed.len() >= n*k_blocks*53` (u64 math);
    ///   PARTS/COUNTER indices are tid/32 < 8 and 0.
    /// - `no_data_race(out, PARTS)`: out[row] written by exactly one
    ///   thread (tid==0 of block row -- injective); each PARTS slot written
    ///   by exactly one thread (lane==0 of warp tid/32) and read by tid==0
    ///   only after the CTA barrier.
    /// - `uniform_barriers`: the single `sync_threads` executes
    ///   unconditionally; the K-loop has a CTA-UNIFORM trip count
    ///   (n_pairs, same for every thread -- the per-warp block ownership
    ///   is a guarded body, not a warp-dependent loop exit).
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            out.len() >= n,
            x.len() >= k_blocks * 256,
            packed.len() >= n * k_blocks * 53,
        ),
    )]
    #[verify(
        no_oob_idx(out, x, packed, PARTS),
        no_data_race(out, PARTS),
        uniform_barriers
    )]
    #[kernel]
    pub fn q6k_gemv_kpar8_db_verified(
        out: &mut [f32],
        x: &[f32],
        packed: &[u32],
        n: u32,
        k_blocks: u32,
    ) {
        /// 8 f32 warp partials for the cross-warp handoff.
        static mut PARTS: SharedArray<f32, 8> = SharedArray::UNINIT;

        let row = thread::blockIdx_x();
        if row >= n {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();
        let warp_id = (tid / 32) as u32;
        let q = lane >> 2; // lane_div4
        let byte_shift = (lane & 3) * 8;
        let sc_shift_even = (lane >> 4) * 8; // 0 or 8
        let sc_shift_odd = sc_shift_even + 16; // 16 or 24

        let mut acc = 0.0_f32;

        // Per-block consume: the register-exchange unpack + 8 unrolled
        // steps, replicated from the PTX. Macro-expanded (not a helper fn):
        // the Lean exporter fail-closes on un-inlined calls.
        macro_rules! consume {
            ($rw:expr, $pw:expr, $blk:expr) => {{
                let ra: u32 = $rw;
                let pa: u32 = $pw;
                let d = f32::from_bits(warp::shuffle(ra, 0));
                let sc_01 = warp::shuffle(ra, 1);
                let sc_23 = warp::shuffle(ra, 2);
                let sc_45 = warp::shuffle(ra, 3);
                let sc_67 = warp::shuffle(ra, 4);
                let ql_a = (warp::shuffle(ra, 5 + q) >> byte_shift) & 255;
                let ql_b = (warp::shuffle(ra, 13 + q) >> byte_shift) & 255;
                let ql_c = (warp::shuffle(ra, 21 + q) >> byte_shift) & 255;
                // ql_d lives in words 29+q: round-1 (Ra) for q<3, Pa lane
                // q-3 for q>=3 -- the PTX's masked shuffle pair + select.
                let ql_d_idx = (29 + q) & 31;
                let ql_d_ra = warp::shuffle(ra, ql_d_idx);
                let ql_d_pa = warp::shuffle(pa, ql_d_idx);
                let ql_d = ((if q < 3 { ql_d_ra } else { ql_d_pa }) >> byte_shift) & 255;
                let qh_0 = (warp::shuffle(pa, (37 + q) & 31) >> byte_shift) & 255;
                let qh_1 = (warp::shuffle(pa, (45 + q) & 31) >> byte_shift) & 255;

                let x_base = ($blk as u64) * 256 + lane as u64;
                // step 0
                {
                    let xv = x[x_base as usize];
                    let sc = ((sc_01 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = (ql_a & 15) | ((qh_0 & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 1
                {
                    let xv = x[(x_base + 32) as usize];
                    let sc = ((sc_01 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = (ql_b & 15) | (((qh_0 >> 2) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 2
                {
                    let xv = x[(x_base + 64) as usize];
                    let sc = ((sc_23 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = ((ql_a >> 4) & 15) | (((qh_0 >> 4) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 3
                {
                    let xv = x[(x_base + 96) as usize];
                    let sc = ((sc_23 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = ((ql_b >> 4) & 15) | (((qh_0 >> 6) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 4
                {
                    let xv = x[(x_base + 128) as usize];
                    let sc = ((sc_45 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = (ql_c & 15) | ((qh_1 & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 5
                {
                    let xv = x[(x_base + 160) as usize];
                    let sc = ((sc_45 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = (ql_d & 15) | (((qh_1 >> 2) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 6
                {
                    let xv = x[(x_base + 192) as usize];
                    let sc = ((sc_67 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = ((ql_c >> 4) & 15) | (((qh_1 >> 4) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 7
                {
                    let xv = x[(x_base + 224) as usize];
                    let sc = ((sc_67 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = ((ql_d >> 4) & 15) | (((qh_1 >> 6) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
            }};
        }

        // K-loop, CTA-UNIFORM TRIP COUNT (the #[verify] uniform-barriers
        // discipline): every thread iterates the same n_pairs; the per-warp
        // block ownership (blk_a = warp_id + 16*pair, block A then A+8) is
        // a guarded body instead of a warp-dependent loop exit. IDENTICAL
        // block order and numerics to the PTX kernel's K-loop.
        let n_pairs = (k_blocks + 15) / 16;
        let mut pair: u32 = 0;
        while pair < n_pairs {
            let blk_a = pair * 16 + warp_id;
            if blk_a < k_blocks {
                let base_a = (row as u64 * k_blocks as u64 + blk_a as u64) * 53;
                let ra = packed[(base_a + lane as u64) as usize];
                let pa = if lane < 21 {
                    packed[(base_a + 32 + lane as u64) as usize]
                } else {
                    0
                };
                // Block B words issued before A's consume (the PTX's
                // memory-level parallelism); branch-skipped when invalid.
                let blk_b = blk_a + 8;
                let (rb, pb) = if blk_b < k_blocks {
                    let base_b = (row as u64 * k_blocks as u64 + blk_b as u64) * 53;
                    let rb = packed[(base_b + lane as u64) as usize];
                    let pb = if lane < 21 {
                        packed[(base_b + 32 + lane as u64) as usize]
                    } else {
                        0
                    };
                    (rb, pb)
                } else {
                    (0, 0)
                };

                consume!(ra, pa, blk_a);
                if blk_b < k_blocks {
                    consume!(rb, pb, blk_b);
                }
            }
            pair += 1;
        }

        // 5-step full-warp xor butterfly (identical to the PTX's
        // shfl.sync.bfly chain).
        acc = acc + warp::shuffle_xor_f32(acc, 16);
        acc = acc + warp::shuffle_xor_f32(acc, 8);
        acc = acc + warp::shuffle_xor_f32(acc, 4);
        acc = acc + warp::shuffle_xor_f32(acc, 2);
        acc = acc + warp::shuffle_xor_f32(acc, 1);

        // Cross-warp handoff -- BARRIER-ORDERED (the provable form; see the
        // module docs for why the PTX's red.release.cta/ld.acquire.cta poll
        // is not certifiable in the current Lean CFG model). Numerics
        // UNCHANGED: identical partial values, identical thread-0
        // sequential sum. The K-loop stays barrier-free (kpar8_db's win);
        // the delta vs the PTX is that warps 1-7 wait at the barrier
        // instead of exiting immediately.
        if lane == 0 {
            PARTS[tid / 32] = acc;
        }
        thread::sync_threads();
        if tid == 0 {
            // Thread-0 SEQUENTIAL sum starting from +0.0 (the PTX's exact
            // add chain -- 0.0 + PARTS[0] matters for a -0.0 first partial).
            let mut sum = 0.0_f32;
            sum = sum + PARTS[0];
            sum = sum + PARTS[1];
            sum = sum + PARTS[2];
            sum = sum + PARTS[3];
            sum = sum + PARTS[4];
            sum = sum + PARTS[5];
            sum = sum + PARTS[6];
            sum = sum + PARTS[7];
            out[row as usize] = sum;
        }
    }

    /// Lean-verified port of the hand-written `q6k_gemv_sm120_kpar8_db_batch`
    /// PTX kernel (kernels/src/q6k_gemv_v4_ptx.rs) -- the m>=2 no-graph
    /// serving batch path (the 2026-12-03 racecheck-allowlist retirement
    /// round). The kpar8_db warp structure with an m-loop over activation
    /// rows: each thread loads its weight-block words ONCE per K-loop
    /// iteration and computes all m rows' FMAs against them, so the weight
    /// matrix is read once per launch for the whole batch.
    ///
    /// PER-ROW BIT-IDENTICAL to the per-row kernels (`q6k_gemv_kpar8_db`
    /// PTX / `q6k_gemv_kpar8_db_verified` twin) by construction: the f5
    /// step products are computed once per block (row-independent) and each
    /// row's FMA order, the block order (blkA = warp_id, +16; A then A+8),
    /// the 5-step butterfly, the lane-0 partials and the thread-0
    /// sequential sum are the db sequence verbatim -- no batch-composition
    /// dependence, at any m in 1..=16.
    ///
    /// Structural deltas vs the PTX (numerics-neutral):
    /// - the PTX keeps the 16 per-row accumulators in LOCAL memory
    ///   (`lacc[64]`); this port uses a per-thread 16-slot window of a
    ///   SharedArray (`LACC[tid*16 + r]`, 16 KiB static smem) -- same
    ///   values through the same arithmetic, and smem is faster than
    ///   local on this access pattern;
    /// - the cross-warp handoff is ONE CTA barrier (the provable form)
    ///   instead of the release/acquire counter poll;
    /// - the K-loop has a CTA-uniform trip count (n_pairs, guarded
    ///   bodies) -- the #[verify] uniform_barriers discipline.
    ///
    /// Lean 4 verification:
    /// - `no_oob_idx(out, x, packed, PARTS, LACC)`: out at r*n + row
    ///   (r < m, row < n, u64 math; the out requires is the LINEAR
    ///   `out.len() >= 16*n` -- the engine pads the batch out buffer to
    ///   a 16-row multiple so every chunk slice keeps the tail; the
    ///   m*n-atom form is unprovable because the unrolled sites' R*n
    ///   indices are numeral-linear and mir_mul_mono cannot link them
    ///   to the m*n atom); x at r*k + blk*256 + s*32 + lane
    ///   (r < m, blk < k_blocks); packed at (row*k_blocks + blk)*53 +
    ///   {0..52}; PARTS at r*8 + warp_id < 128 (m <= 16, warp_id < 8);
    ///   LACC at tid*16 + r < 4096 (tid < 256, r < 16).
    /// - `no_data_race(out, PARTS, LACC)`: out[r*n+row] written by exactly
    ///   one thread (tid==0 of block `row`); each PARTS slot written by
    ///   exactly one thread (lane==0 of warp warp_id, row iteration r);
    ///   each LACC slot written/read ONLY by its owning thread
    ///   (tid*16 + r is injective across threads for r < 16).
    /// - `uniform_barriers`: the single `sync_threads` executes
    ///   unconditionally after CTA-uniform loops (n_pairs, m are uniform
    ///   parameters).
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            out.len() >= 16 * n,
            x.len() >= m * k_blocks * 256,
            packed.len() >= n * k_blocks * 53,
            m <= 16,
        ),
    )]
    #[verify(
        no_oob_idx(out, x, packed, PARTS, LACC),
        no_data_race(out, PARTS, LACC),
        uniform_barriers
    )]
    #[kernel]
    pub fn q6k_gemv_kpar8_db_batch_verified(
        out: &mut [f32],
        x: &[f32],
        packed: &[u32],
        n: u32,
        k_blocks: u32,
        m: u32,
    ) {
        /// 16 rows x 8 warps cross-warp partials (the PTX's smem_buf[0..512]).
        static mut PARTS: SharedArray<f32, 128> = SharedArray::UNINIT;
        /// Per-thread row accumulators: thread tid owns LACC[tid*16 + r]
        /// for r in 0..m (the PTX's local-memory lacc[64]).
        static mut LACC: SharedArray<f32, 4096> = SharedArray::UNINIT;

        let row = thread::blockIdx_x();
        if row >= n {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();
        let warp_id = (tid / 32) as u32;
        let q = lane >> 2; // lane_div4
        let byte_shift = (lane & 3) * 8;
        let sc_shift_even = (lane >> 4) * 8; // 0 or 8
        let sc_shift_odd = sc_shift_even + 16; // 16 or 24
        let lslot = tid * 16; // this thread's LACC window

        // Zero lacc[0..16) -- STRAIGHT-LINE, no loop: every LACC read must be
        // dominated by an unconditional init store (the Lean
        // sharedInitDominators check cannot certify a LOOP-BODY writer -- the
        // body is CFG-bypassable at m < 16, leaving the K-loop/butterfly LACC
        // reads "exposed"). Rows >= m stay zero -- the K-loop's r < m guard
        // skips them, so numerics are unchanged. 16 literal statements (the
        // #[verify] rewriter does not lift static-mut accesses inside macro
        // expansions).
        LACC[lslot] = 0.0_f32;
        LACC[lslot + 1] = 0.0_f32;
        LACC[lslot + 2] = 0.0_f32;
        LACC[lslot + 3] = 0.0_f32;
        LACC[lslot + 4] = 0.0_f32;
        LACC[lslot + 5] = 0.0_f32;
        LACC[lslot + 6] = 0.0_f32;
        LACC[lslot + 7] = 0.0_f32;
        LACC[lslot + 8] = 0.0_f32;
        LACC[lslot + 9] = 0.0_f32;
        LACC[lslot + 10] = 0.0_f32;
        LACC[lslot + 11] = 0.0_f32;
        LACC[lslot + 12] = 0.0_f32;
        LACC[lslot + 13] = 0.0_f32;
        LACC[lslot + 14] = 0.0_f32;
        LACC[lslot + 15] = 0.0_f32;

        // Per-block unpack: the register-exchange consume into the 8
        // row-independent step products f5_0..f5_7 (the db multiply
        // order), computed ONCE per block. Macro-expanded (the Lean
        // exporter fail-closes on un-inlined calls); NOTE the macro
        // touches NO statics -- the #[verify] rewriter does not lift
        // static-mut accesses inside macro expansions (E0133), so the
        // LACC row loops are written out literally for blocks A and B.
        macro_rules! unpack_f5 {
            ($rw:expr, $pw:expr) => {{
                let ra: u32 = $rw;
                let pa: u32 = $pw;
                let d = f32::from_bits(warp::shuffle(ra, 0));
                let sc_01 = warp::shuffle(ra, 1);
                let sc_23 = warp::shuffle(ra, 2);
                let sc_45 = warp::shuffle(ra, 3);
                let sc_67 = warp::shuffle(ra, 4);
                let ql_a = (warp::shuffle(ra, 5 + q) >> byte_shift) & 255;
                let ql_b = (warp::shuffle(ra, 13 + q) >> byte_shift) & 255;
                let ql_c = (warp::shuffle(ra, 21 + q) >> byte_shift) & 255;
                let ql_d_idx = (29 + q) & 31;
                let ql_d_ra = warp::shuffle(ra, ql_d_idx);
                let ql_d_pa = warp::shuffle(pa, ql_d_idx);
                let ql_d = ((if q < 3 { ql_d_ra } else { ql_d_pa }) >> byte_shift) & 255;
                let qh_0 = (warp::shuffle(pa, (37 + q) & 31) >> byte_shift) & 255;
                let qh_1 = (warp::shuffle(pa, (45 + q) & 31) >> byte_shift) & 255;

                let f5_0 = {
                    let sc = ((sc_01 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = (ql_a & 15) | ((qh_0 & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    f5 * v
                };
                let f5_1 = {
                    let sc = ((sc_01 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = (ql_b & 15) | (((qh_0 >> 2) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    f5 * v
                };
                let f5_2 = {
                    let sc = ((sc_23 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = ((ql_a >> 4) & 15) | (((qh_0 >> 4) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    f5 * v
                };
                let f5_3 = {
                    let sc = ((sc_23 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = ((ql_b >> 4) & 15) | (((qh_0 >> 6) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    f5 * v
                };
                let f5_4 = {
                    let sc = ((sc_45 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = (ql_c & 15) | ((qh_1 & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    f5 * v
                };
                let f5_5 = {
                    let sc = ((sc_45 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = (ql_d & 15) | (((qh_1 >> 2) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    f5 * v
                };
                let f5_6 = {
                    let sc = ((sc_67 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = ((ql_c >> 4) & 15) | (((qh_1 >> 4) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    f5 * v
                };
                let f5_7 = {
                    let sc = ((sc_67 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = ((ql_d >> 4) & 15) | (((qh_1 >> 6) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    f5 * v
                };
                (f5_0, f5_1, f5_2, f5_3, f5_4, f5_5, f5_6, f5_7)
            }};
        }

        // K-loop, CTA-UNIFORM trip count; per-warp block ownership as a
        // guarded body. IDENTICAL block order to the PTX db_batch.
        let n_pairs = (k_blocks + 15) / 16;
        let mut pair: u32 = 0;
        while pair < n_pairs {
            let blk_a = pair * 16 + warp_id;
            if blk_a < k_blocks {
                let base_a = (row as u64 * k_blocks as u64 + blk_a as u64) * 53;
                let ra = packed[(base_a + lane as u64) as usize];
                let pa = if lane < 21 {
                    packed[(base_a + 32 + lane as u64) as usize]
                } else {
                    0
                };
                // Block B words issued before A's consume (the PTX's
                // memory-level parallelism); branch-skipped when invalid.
                let blk_b = blk_a + 8;
                let (rb, pb) = if blk_b < k_blocks {
                    let base_b = (row as u64 * k_blocks as u64 + blk_b as u64) * 53;
                    let rb = packed[(base_b + lane as u64) as usize];
                    let pb = if lane < 21 {
                        packed[(base_b + 32 + lane as u64) as usize]
                    } else {
                        0
                    };
                    (rb, pb)
                } else {
                    (0, 0)
                };

                // -- Block A: f5 once, then all m rows (the PTX's RLOOP_A).
                let (fa0, fa1, fa2, fa3, fa4, fa5, fa6, fa7) = unpack_f5!(ra, pa);
                let mut r: u32 = 0;
                while r < m {
                    // (r*k_blocks + blk)*256 == r*k256 + blk*256 in u64; the
                    // single-product form is the shape the Lean automation
                    // proves against x.len() >= m*k_blocks*256 (mir_mul_mono
                    // cannot link the hoisted k256 product to the requires).
                    let xb = ((r as u64) * (k_blocks as u64) + blk_a as u64) * 256 + lane as u64;
                    let mut a = LACC[lslot + r as usize];
                    a = fa0.mul_add(x[xb as usize], a);
                    a = fa1.mul_add(x[(xb + 32) as usize], a);
                    a = fa2.mul_add(x[(xb + 64) as usize], a);
                    a = fa3.mul_add(x[(xb + 96) as usize], a);
                    a = fa4.mul_add(x[(xb + 128) as usize], a);
                    a = fa5.mul_add(x[(xb + 160) as usize], a);
                    a = fa6.mul_add(x[(xb + 192) as usize], a);
                    a = fa7.mul_add(x[(xb + 224) as usize], a);
                    LACC[lslot + r as usize] = a;
                    r += 1;
                }

                // -- Block B (skipped entirely when blkB >= k_blocks).
                if blk_b < k_blocks {
                    let (fb0, fb1, fb2, fb3, fb4, fb5, fb6, fb7) = unpack_f5!(rb, pb);
                    let mut r: u32 = 0;
                    while r < m {
                        let xb = ((r as u64) * (k_blocks as u64) + blk_b as u64) * 256 + lane as u64;
                        let mut a = LACC[lslot + r as usize];
                        a = fb0.mul_add(x[xb as usize], a);
                        a = fb1.mul_add(x[(xb + 32) as usize], a);
                        a = fb2.mul_add(x[(xb + 64) as usize], a);
                        a = fb3.mul_add(x[(xb + 96) as usize], a);
                        a = fb4.mul_add(x[(xb + 128) as usize], a);
                        a = fb5.mul_add(x[(xb + 160) as usize], a);
                        a = fb6.mul_add(x[(xb + 192) as usize], a);
                        a = fb7.mul_add(x[(xb + 224) as usize], a);
                        LACC[lslot + r as usize] = a;
                        r += 1;
                    }
                }
            }
            pair += 1;
        }

        // Per-row reduction: 5-step full-warp butterfly, lane 0 stores the
        // warp partial at PARTS[r*8 + warp_id] (the PTX's RRED).
        let mut r: u32 = 0;
        while r < m {
            let mut acc = LACC[lslot + r as usize];
            acc = acc + warp::shuffle_xor_f32(acc, 16);
            acc = acc + warp::shuffle_xor_f32(acc, 8);
            acc = acc + warp::shuffle_xor_f32(acc, 4);
            acc = acc + warp::shuffle_xor_f32(acc, 2);
            acc = acc + warp::shuffle_xor_f32(acc, 1);
            if lane == 0 {
                PARTS[(r as usize) * 8 + warp_id as usize] = acc;
            }
            r += 1;
        }

        // Cross-warp handoff -- BARRIER-ORDERED (the provable form; the
        // PTX's red.release.cta/ld.acquire.cta poll is not certifiable in
        // the Lean CFG model). Numerics UNCHANGED: identical partial
        // values, identical thread-0 sequential sums.
        thread::sync_threads();
        if tid == 0 {
            // 16 UNROLLED guarded row-sums -- CONSTANT r per site. A havoc'd
            // loop r makes the out[r*n + row] write-pair race VC nonlinear
            // (omega cannot cancel the variable coefficient on n); with
            // constant r every collision pair is linear arithmetic (same
            // site: k*n cancels; cross site: (k-k')*n vs |bx2-bx1| < n).
            // Per-row add chain and write index are IDENTICAL to the PTX.
            if 0 < m {
                let mut sum = 0.0_f32;
                sum = sum + PARTS[0];
                sum = sum + PARTS[1];
                sum = sum + PARTS[2];
                sum = sum + PARTS[3];
                sum = sum + PARTS[4];
                sum = sum + PARTS[5];
                sum = sum + PARTS[6];
                sum = sum + PARTS[7];
                out[(row as u64) as usize] = sum;
            }
            if 1 < m {
                let base = 8;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((1 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 2 < m {
                let base = 16;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((2 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 3 < m {
                let base = 24;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((3 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 4 < m {
                let base = 32;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((4 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 5 < m {
                let base = 40;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((5 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 6 < m {
                let base = 48;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((6 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 7 < m {
                let base = 56;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((7 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 8 < m {
                let base = 64;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((8 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 9 < m {
                let base = 72;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((9 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 10 < m {
                let base = 80;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((10 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 11 < m {
                let base = 88;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((11 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 12 < m {
                let base = 96;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((12 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 13 < m {
                let base = 104;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((13 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 14 < m {
                let base = 112;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((14 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
            if 15 < m {
                let base = 120;
                let mut sum = 0.0_f32;
                sum = sum + PARTS[base];
                sum = sum + PARTS[base + 1];
                sum = sum + PARTS[base + 2];
                sum = sum + PARTS[base + 3];
                sum = sum + PARTS[base + 4];
                sum = sum + PARTS[base + 5];
                sum = sum + PARTS[base + 6];
                sum = sum + PARTS[base + 7];
                out[((15 as u64) * (n as u64) + row as u64) as usize] = sum;
            }
        }
    }

    /// Lean-verified port of the hand-written `q6k_gemv_sm120_kpar8_moe`
    /// PTX kernel (kernels/src/q6k_gemv_v4_ptx.rs) -- the MLA grouped Q6K
    /// down-projection (mla-fast3/4): the kpar8_db warp structure over a
    /// CONTIGUOUS [n_experts, n_rows, k_blocks, 53-u32] native-Q6K blob
    /// with device-read expert ids and per-slot activation rows.
    ///
    /// Grid (n_slots, n_rows): blockIdx.x = selection slot, blockIdx.y =
    /// output neuron. The expert id e = sel[slot] selects the blob slice
    /// at global weight row `e * n_rows + row`; the activation row is
    /// `slot * x_row_stride`; the output lands at
    /// `slot * out_row_stride + row` (slot-major).
    ///
    /// PER-(slot, neuron) BIT-IDENTICAL to the per-row db kernels on the
    /// same blob bytes by construction (same consume, block order,
    /// butterfly, lane-0 partials, thread-0 sequential sum).
    ///
    /// Structural deltas vs the PTX (numerics-neutral for every VALID
    /// sel -- recorded honestly):
    /// - the PTX TRUSTS sel[k] < n_experts (host-checked); this port
    ///   CLAMPS e into [0, n_experts) so the packed reads are provably
    ///   in-bounds for ANY device sel content (the engine's device-side
    ///   router always emits valid ids, so the clamp is dead code in
    ///   production -- but the PTX kernel would read out of bounds on a
    ///   malformed router, and this port lands on a deterministic
    ///   in-range expert via the mod instead:
    ///   strictly safer, never different on valid input);
    /// - the cross-warp handoff is ONE CTA barrier (the provable form)
    ///   instead of the release/acquire counter poll;
    /// - the K-loop has a CTA-uniform trip count (guarded bodies).
    ///
    /// ABI NOTE: unlike the PTX moe entry (8 raw pointers/scalars), this
    /// kernel takes Rust slices ({ptr, len} pairs) plus the extra
    /// n_slots/n_experts bounds params and the two host-computed additive
    /// strides (e_stride = n_rows*k_blocks*53, row_stride = k_blocks*53 --
    /// the flattened index form the Lean automation proves) -- the tempura
    /// host wrapper launches it through its own parameter array.
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 2,
        block = (256, 1, 1),
        requires = (
            n_slots >= 1,
            n_experts >= 1,
            n_rows >= 1,
            k_blocks >= 1,
            sel.len() >= n_slots,
            x.len() >= (n_slots - 1) * x_row_stride + k_blocks * 256,
            out.len() >= (n_slots - 1) * out_row_stride + n_rows,
            packed.len() >= (n_experts - 1) * e_stride + (n_rows - 1) * row_stride + (k_blocks - 1) * 53 + 53,
        ),
    )]
    #[verify(
        no_oob_idx(out, sel, x, packed, PARTS),
        no_data_race(out, PARTS),
        uniform_barriers
    )]
    #[kernel]
    pub fn q6k_gemv_kpar8_moe_verified(
        out: &mut [f32],
        sel: &[u32],
        x: &[f32],
        packed: &[u32],
        n_rows: u32,
        k_blocks: u32,
        x_row_stride: u32,
        out_row_stride: u32,
        n_slots: u32,
        n_experts: u32,
        e_stride: u32,
        row_stride: u32,
    ) {
        /// 8 f32 warp partials for the cross-warp handoff.
        static mut PARTS: SharedArray<f32, 8> = SharedArray::UNINIT;

        let slot = thread::blockIdx_x();
        let row = thread::blockIdx_y();
        // Guarded body (NOT early returns): the early-return form made
        // the write's block-index values flow through the pair-loop
        // header joins as havoc'd COPIES (hvc_510/hvc_511) whose link to
        // the guard's path condition survived only as a mod-2^32 residue
        // -- the mono facts fired on a different copy than the write
        // index used. A single dominating guard keeps the bound adjacent
        // to every use. CTA-uniform (block coordinates), so the
        // sync_threads inside stays uniform.
        if row < n_rows && slot < n_slots {

        // e = sel[slot], clamped into [0, n_experts) -- numerics-neutral
        // for every valid sel, provably in-bounds for ANY device sel
        // content. u32 domain: a negative i32 reinterprets as a huge u32
        // and clamps to 0 exactly like the old i32 form. (A u32 `%`
        // clamp was tried in r4 and REVERTED: the uniformity checker
        // cannot see that rem-of-loaded-by-uniform-param preserves
        // warp uniformity -- mirUni_valid failed.)
        let e_raw = sel[slot as usize];
        let e: u32 = if e_raw < n_experts { e_raw } else { 0 };

        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();
        let warp_id = (tid / 32) as u32;
        let q = lane >> 2; // lane_div4
        let byte_shift = (lane & 3) * 8;
        let sc_shift_even = (lane >> 4) * 8; // 0 or 8
        let sc_shift_odd = sc_shift_even + 16; // 16 or 24

        // Flattened additive weight-row base: the OLD form
        // ((e*n_rows + row)*k_blocks + blk)*53 equals
        // e*(n_rows*k_blocks*53) + row*(k_blocks*53) + blk*53 by
        // distributivity (exact in u64, no overflow at these bounds),
        // but the Lean side could not prove it: the product-of-a-sum
        // breaks the mir_mul_mono shapes (the m*n = (m-1)*n + n sum
        // identity is not injectable), and the nested tree exceeded the
        // model's 36-node symbolic budget (the ptr offset widened to
        // .unk -> indexOpt none -> validSymFunc false). The additive
        // form passes the host-computed strides as u32 params (1-node
        // leaves) so every product in the index is a plain
        // havoc/scalar x param mono step.
        let e_base = (e as u64) * (e_stride as u64);
        let r_base = (row as u64) * (row_stride as u64);
        let xslot = (slot as u64) * (x_row_stride as u64);

        let mut acc = 0.0_f32;

        // Per-block consume: the register-exchange unpack + 8 unrolled
        // steps, replicated from the PTX (macro-expanded -- the Lean
        // exporter fail-closes on un-inlined calls).
        macro_rules! consume_moe {
            ($rw:expr, $pw:expr, $blk:expr) => {{
                let ra: u32 = $rw;
                let pa: u32 = $pw;
                let d = f32::from_bits(warp::shuffle(ra, 0));
                let sc_01 = warp::shuffle(ra, 1);
                let sc_23 = warp::shuffle(ra, 2);
                let sc_45 = warp::shuffle(ra, 3);
                let sc_67 = warp::shuffle(ra, 4);
                let ql_a = (warp::shuffle(ra, 5 + q) >> byte_shift) & 255;
                let ql_b = (warp::shuffle(ra, 13 + q) >> byte_shift) & 255;
                let ql_c = (warp::shuffle(ra, 21 + q) >> byte_shift) & 255;
                let ql_d_idx = (29 + q) & 31;
                let ql_d_ra = warp::shuffle(ra, ql_d_idx);
                let ql_d_pa = warp::shuffle(pa, ql_d_idx);
                let ql_d = ((if q < 3 { ql_d_ra } else { ql_d_pa }) >> byte_shift) & 255;
                let qh_0 = (warp::shuffle(pa, (37 + q) & 31) >> byte_shift) & 255;
                let qh_1 = (warp::shuffle(pa, (45 + q) & 31) >> byte_shift) & 255;

                let x_base = xslot + ($blk as u64) * 256 + lane as u64;
                // step 0
                {
                    let xv = x[x_base as usize];
                    let sc = ((sc_01 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = (ql_a & 15) | ((qh_0 & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 1
                {
                    let xv = x[(x_base + 32) as usize];
                    let sc = ((sc_01 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = (ql_b & 15) | (((qh_0 >> 2) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 2
                {
                    let xv = x[(x_base + 64) as usize];
                    let sc = ((sc_23 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = ((ql_a >> 4) & 15) | (((qh_0 >> 4) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 3
                {
                    let xv = x[(x_base + 96) as usize];
                    let sc = ((sc_23 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = ((ql_b >> 4) & 15) | (((qh_0 >> 6) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 4
                {
                    let xv = x[(x_base + 128) as usize];
                    let sc = ((sc_45 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = (ql_c & 15) | ((qh_1 & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 5
                {
                    let xv = x[(x_base + 160) as usize];
                    let sc = ((sc_45 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = (ql_d & 15) | (((qh_1 >> 2) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 6
                {
                    let xv = x[(x_base + 192) as usize];
                    let sc = ((sc_67 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = ((ql_c >> 4) & 15) | (((qh_1 >> 4) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 7
                {
                    let xv = x[(x_base + 224) as usize];
                    let sc = ((sc_67 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = ((ql_d >> 4) & 15) | (((qh_1 >> 6) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
            }};
        }

        // K-loop, CTA-UNIFORM trip count; per-warp block ownership as a
        // guarded body. IDENTICAL block order to the PTX moe kernel.
        let n_pairs = (k_blocks + 15) / 16;
        let mut pair: u32 = 0;
        while pair < n_pairs {
            let blk_a = pair * 16 + warp_id;
            if blk_a < k_blocks {
                let base_a = e_base + r_base + (blk_a as u64) * 53;
                let ra = packed[(base_a + lane as u64) as usize];
                let pa = if lane < 21 {
                    packed[(base_a + 32 + lane as u64) as usize]
                } else {
                    0
                };
                let blk_b = blk_a + 8;
                let (rb, pb) = if blk_b < k_blocks {
                    let base_b = e_base + r_base + (blk_b as u64) * 53;
                    let rb = packed[(base_b + lane as u64) as usize];
                    let pb = if lane < 21 {
                        packed[(base_b + 32 + lane as u64) as usize]
                    } else {
                        0
                    };
                    (rb, pb)
                } else {
                    (0, 0)
                };

                consume_moe!(ra, pa, blk_a);
                if blk_b < k_blocks {
                    consume_moe!(rb, pb, blk_b);
                }
            }
            pair += 1;
        }

        // 5-step full-warp xor butterfly (identical to the PTX's
        // shfl.sync.bfly chain).
        acc = acc + warp::shuffle_xor_f32(acc, 16);
        acc = acc + warp::shuffle_xor_f32(acc, 8);
        acc = acc + warp::shuffle_xor_f32(acc, 4);
        acc = acc + warp::shuffle_xor_f32(acc, 2);
        acc = acc + warp::shuffle_xor_f32(acc, 1);

        // Cross-warp handoff -- BARRIER-ORDERED (the provable form).
        // Numerics UNCHANGED: identical partial values, identical
        // thread-0 sequential sum.
        if lane == 0 {
            PARTS[tid / 32] = acc;
        }
        thread::sync_threads();
        if tid == 0 {
            // Thread-0 SEQUENTIAL sum starting from +0.0 (the PTX's
            // exact add chain).
            let mut sum = 0.0_f32;
            sum = sum + PARTS[0];
            sum = sum + PARTS[1];
            sum = sum + PARTS[2];
            sum = sum + PARTS[3];
            sum = sum + PARTS[4];
            sum = sum + PARTS[5];
            sum = sum + PARTS[6];
            sum = sum + PARTS[7];
            // The write uses the TOP-of-kernel slot/row reads (the same
            // symbolic values as the thread's block coordinates -- the
            // race VC needs the write index tied to the coordinate havoc
            // atoms; a r3 experiment re-reading the sregs fresh at the
            // write fixed the no-OOB VC but BROKE the race VC: the fresh
            // havoc copies are independent of the thread's coordinates,
            // so two hypothetical threads could collide on one index).
            out[((slot as u64) * (out_row_stride as u64) + row as u64) as usize] = sum;
        }
        }
    }


    /// mbarrier-handoff variant of the verified kpar8_db twin (the
    /// 2026-12-03 allowlist-retirement attempt): identical numerics to
    /// `q6k_gemv_kpar8_db_verified` (same K-loop, butterfly, lane-0
    /// partials, thread-0 sequential sum), but the cross-warp handoff is
    /// an mbarrier arrive/wait (ManagedBarrier -- the Lean CFG model's
    /// RECOGNIZED alternative to the release/acquire poll, which is not
    /// expressible) instead of `sync_threads`. Warps 1-7 exit right after
    /// their lane-0 arrival (the PTX kernel's early exit, restored);
    /// thread 0 (warp 0 lane 0) arrives, waits, then sums.
    ///
    /// Handoff shape: expected arrival count 8 (lane 0 of each of the 8
    /// warps arrives exactly once, AFTER storing its own PARTS slot --
    /// mbarrier.arrive's release semantics order the same-thread store;
    /// thread 0's wait completes only when all 8 arrivals have landed,
    /// then its PARTS reads are ordered by the wait's acquire). The
    /// barrier is initialized once at kernel entry by thread 0
    /// (mbarrier.init + fence, then a double sync_threads publishes the
    /// init -- see the Blackwell DEFER_BLOCKING note in the body).
    ///
    /// RISK (recorded): the 2026-10-29 hand-rolled PTX mbarrier handoff
    /// RACED on this hw/ptxas (try_wait passed before the partials were
    /// visible -- see the q6k_gemv_v4_ptx.rs header). This variant uses
    /// the library's blocking `wait` (a test_wait spin) with same-thread
    /// store-then-arrive; the crate harness gates it bitwise vs the
    /// exact-order CPU oracle across repeated launches, and racecheck
    /// adjudicates the smem hazards. If it races, the honest boundary in
    /// docs/status extends to cover the library-managed form too.
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            out.len() >= n,
            x.len() >= k_blocks * 256,
            packed.len() >= n * k_blocks * 53,
        ),
    )]
    #[verify(
        no_oob_idx(out, x, packed, PARTS),
        no_data_race(out, PARTS),
        uniform_barriers
    )]
    #[kernel]
    pub fn q6k_gemv_kpar8_db_mbar(
        out: &mut [f32],
        x: &[f32],
        packed: &[u32],
        n: u32,
        k_blocks: u32,
    ) {
        /// 8 f32 warp partials for the cross-warp handoff.
        static mut PARTS: SharedArray<f32, 8> = SharedArray::UNINIT;
        /// The mbarrier for the producer->consumer handoff (8 arrivals).
        /// Raw `mbarrier_*` calls on this static are the #[verify]
        /// grammar's recognized form (the macro lifts them into
        /// compiler-scoped unsafe blocks); the ManagedBarrier typestate
        /// methods are NOT recognized.
        static mut BAR: cuda_device::barrier::Barrier = cuda_device::barrier::Barrier::UNINIT;

        let row = thread::blockIdx_x();
        if row >= n {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();
        let warp_id = (tid / 32) as u32;
        let q = lane >> 2; // lane_div4
        let byte_shift = (lane & 3) * 8;
        let sc_shift_even = (lane >> 4) * 8; // 0 or 8
        let sc_shift_odd = sc_shift_even + 16; // 16 or 24

        let mut acc = 0.0_f32;

        // Barrier init (uniform, at kernel entry): thread 0 runs
        // mbarrier.init(count=8) + the proxy fence, then TWO sync_threads
        // publish it CTA-wide -- the Blackwell lesson from the cp.async
        // kernel (q6k_gemv_v4_ptx.rs): bar.sync lowers to
        // BAR.SYNC.DEFER_BLOCKING and mbarrier ops do NOT require
        // completion, so a single barrier can let an arrive-on hit an
        // mbarrier whose init has not landed; a SECOND bar.sync forces
        // the first to complete.
        if tid == 0 {
            cuda_device::barrier::mbarrier_init(&raw mut BAR, 8);
            cuda_device::barrier::fence_proxy_async_shared_cta();
        }
        thread::sync_threads();
        thread::sync_threads();

        // Per-block consume: identical to the verified twin (macro-expanded
        // -- the Lean exporter fail-closes on un-inlined calls).
        macro_rules! consume {
            ($rw:expr, $pw:expr, $blk:expr) => {{
                let ra: u32 = $rw;
                let pa: u32 = $pw;
                let d = f32::from_bits(warp::shuffle(ra, 0));
                let sc_01 = warp::shuffle(ra, 1);
                let sc_23 = warp::shuffle(ra, 2);
                let sc_45 = warp::shuffle(ra, 3);
                let sc_67 = warp::shuffle(ra, 4);
                let ql_a = (warp::shuffle(ra, 5 + q) >> byte_shift) & 255;
                let ql_b = (warp::shuffle(ra, 13 + q) >> byte_shift) & 255;
                let ql_c = (warp::shuffle(ra, 21 + q) >> byte_shift) & 255;
                let ql_d_idx = (29 + q) & 31;
                let ql_d_ra = warp::shuffle(ra, ql_d_idx);
                let ql_d_pa = warp::shuffle(pa, ql_d_idx);
                let ql_d = ((if q < 3 { ql_d_ra } else { ql_d_pa }) >> byte_shift) & 255;
                let qh_0 = (warp::shuffle(pa, (37 + q) & 31) >> byte_shift) & 255;
                let qh_1 = (warp::shuffle(pa, (45 + q) & 31) >> byte_shift) & 255;

                let x_base = ($blk as u64) * 256 + lane as u64;
                // step 0
                {
                    let xv = x[x_base as usize];
                    let sc = ((sc_01 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = (ql_a & 15) | ((qh_0 & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 1
                {
                    let xv = x[(x_base + 32) as usize];
                    let sc = ((sc_01 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = (ql_b & 15) | (((qh_0 >> 2) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 2
                {
                    let xv = x[(x_base + 64) as usize];
                    let sc = ((sc_23 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = ((ql_a >> 4) & 15) | (((qh_0 >> 4) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 3
                {
                    let xv = x[(x_base + 96) as usize];
                    let sc = ((sc_23 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = ((ql_b >> 4) & 15) | (((qh_0 >> 6) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 4
                {
                    let xv = x[(x_base + 128) as usize];
                    let sc = ((sc_45 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = (ql_c & 15) | ((qh_1 & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 5
                {
                    let xv = x[(x_base + 160) as usize];
                    let sc = ((sc_45 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = (ql_d & 15) | (((qh_1 >> 2) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 6
                {
                    let xv = x[(x_base + 192) as usize];
                    let sc = ((sc_67 >> sc_shift_even) & 255) as f32 - 128.0;
                    let q6 = ((ql_c >> 4) & 15) | (((qh_1 >> 4) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
                // step 7
                {
                    let xv = x[(x_base + 224) as usize];
                    let sc = ((sc_67 >> sc_shift_odd) & 255) as f32 - 128.0;
                    let q6 = ((ql_d >> 4) & 15) | (((qh_1 >> 6) & 3) << 4);
                    let v = (q6 as f32) - 32.0;
                    let f5 = d * sc;
                    let f5 = f5 * v;
                    acc = f5.mul_add(xv, acc);
                }
            }};
        }

        // K-loop: CTA-UNIFORM trip count, identical block order/numerics to
        // the verified twin and the PTX kernel.
        let n_pairs = (k_blocks + 15) / 16;
        let mut pair: u32 = 0;
        while pair < n_pairs {
            let blk_a = pair * 16 + warp_id;
            if blk_a < k_blocks {
                let base_a = (row as u64 * k_blocks as u64 + blk_a as u64) * 53;
                let ra = packed[(base_a + lane as u64) as usize];
                let pa = if lane < 21 {
                    packed[(base_a + 32 + lane as u64) as usize]
                } else {
                    0
                };
                let blk_b = blk_a + 8;
                let (rb, pb) = if blk_b < k_blocks {
                    let base_b = (row as u64 * k_blocks as u64 + blk_b as u64) * 53;
                    let rb = packed[(base_b + lane as u64) as usize];
                    let pb = if lane < 21 {
                        packed[(base_b + 32 + lane as u64) as usize]
                    } else {
                        0
                    };
                    (rb, pb)
                } else {
                    (0, 0)
                };

                consume!(ra, pa, blk_a);
                if blk_b < k_blocks {
                    consume!(rb, pb, blk_b);
                }
            }
            pair += 1;
        }

        // 5-step full-warp xor butterfly (identical to the PTX's
        // shfl.sync.bfly chain).
        acc = acc + warp::shuffle_xor_f32(acc, 16);
        acc = acc + warp::shuffle_xor_f32(acc, 8);
        acc = acc + warp::shuffle_xor_f32(acc, 4);
        acc = acc + warp::shuffle_xor_f32(acc, 2);
        acc = acc + warp::shuffle_xor_f32(acc, 1);

        // Cross-warp handoff -- MBARRIER arrive/wait. Lane 0 of each warp
        // stores its partial then arrives (8 arrivals); every thread NOT
        // involved in the consume exits immediately (the PTX kernel's
        // early exit). Thread 0 (warp 0 lane 0) arrives, WAITS for all 8
        // (a test_wait spin -- the recognized mbarrier form; the
        // `mbarrier_wait` helper is an un-inlined call the exporter
        // rejects), then sums -- mbarrier completion orders the PARTS
        // writes before the reads (the Lean model's mbarReady edge;
        // racecheck models it too). Identical values and sum order to
        // both other variants.
        if lane == 0 {
            PARTS[tid / 32] = acc;
            let token = cuda_device::barrier::mbarrier_arrive(&raw mut BAR);
            if warp_id == 0 {
                while !cuda_device::barrier::mbarrier_test_wait(&raw mut BAR, token) {
                    // spin
                }
                // Thread-0 SEQUENTIAL sum starting from +0.0 (identical to
                // the PTX / verified-twin add chain).
                let mut sum = 0.0_f32;
                sum = sum + PARTS[0];
                sum = sum + PARTS[1];
                sum = sum + PARTS[2];
                sum = sum + PARTS[3];
                sum = sum + PARTS[4];
                sum = sum + PARTS[5];
                sum = sum + PARTS[6];
                sum = sum + PARTS[7];
                out[row as usize] = sum;
            }
        }
    }
}

// -- Host-side correctness test ------------------------------------------------

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.default_stream();

    let n: usize = 32;
    let k_blocks: usize = 1;
    let k = k_blocks * 256;

    let x_host: Vec<f32> = vec![1.0_f32; k];

    // Build packed weights (53 u32/block, native ql+qh format):
    //   d = 1.0, all group scales = 1 (stored as bias-128 u8 = 129 = 0x81)
    //   all q_full = 32 (-> weight = 0.0)
    //   q_full=32 = 0x20: lo nibble = 0, hi 2-bits = 2
    //   ql: all nibbles = 0 -> all ql bytes = 0x00
    //   qh: all 4 bit-pairs = 2 (=0b10) -> qh byte = 0b10_10_10_10 = 0xAA
    // Expected output: 0.0 for all neurons.
    let packed_u32s = n * k_blocks * 53;
    let mut packed_host = vec![0u32; packed_u32s];
    for row in 0..n {
        for blk in 0..k_blocks {
            let base = (row * k_blocks + blk) * 53;
            // slot 0: d = 1.0
            packed_host[base] = 1.0_f32.to_bits();
            // slots 1..5: 16 scales = 1 as bias-128 u8 -> 1+128=129=0x81
            for w in 0..4usize {
                packed_host[base + 1 + w] = 0x81818181_u32;
            }
            // slots 5..37: ql = all 0x00 (all nibbles = 0)
            for w in 0..32usize {
                packed_host[base + 5 + w] = 0x00000000_u32;
            }
            // slots 37..53: qh = 0xAA (each pair of bits = 2 = 0b10)
            for w in 0..16usize {
                packed_host[base + 37 + w] = 0xAAAAAAAA_u32;
            }
        }
    }

    let x_dev        = DeviceBuffer::from_host(&stream, &x_host).expect("upload x");
    let mut p_dev    = DeviceBuffer::from_host(&stream, &packed_host).expect("upload packed");
    let mut out_dev  = DeviceBuffer::<f32>::zeroed(&stream, n).expect("alloc out");
    let mut out_dev2 = DeviceBuffer::<f32>::zeroed(&stream, n).expect("alloc out2");

    // SAFETY: this module's embedded artifact is the PTX compiled from this
    // same cuda_module (the crate's own binary). The new contracted kernel's
    // requires are enforced by the test launches below.
    let module = unsafe { kernels::load(&ctx) }.expect("load oxide q6k module");

    let wpb = WARPS_PER_BLOCK as usize;
    let grid_x = (n + wpb - 1) / wpb;
    let cfg = LaunchConfig {
        grid_dim:  (grid_x as u32, 1, 1),
        block_dim: (WARPS_PER_BLOCK * 32, 1, 1),
        shared_mem_bytes: 0,
    };

    // kpar: one block per output row, 8 warps/block, 32 bytes smem.
    let cfg_kpar = LaunchConfig {
        grid_dim:  (n as u32, 1, 1),
        block_dim: (WARPS_PER_BLOCK_KPAR * 32, 1, 1),
        shared_mem_bytes: WARPS_PER_BLOCK_KPAR * 4,
    };

    let mut out_dev_kpar = DeviceBuffer::<f32>::zeroed(&stream, n).expect("alloc out_kpar");

    // -- Test 1: q_full=32 -> weight=0.0 ----------------------------------------
    unsafe {
        module.q6k_gemv_dp4a_base(
            stream.as_ref(), cfg, &mut out_dev, &x_dev, &p_dev, n as u32, k_blocks as u32,
        )
    }.expect("v1 launch");

    unsafe {
        module.q6k_gemv_dp4a(
            stream.as_ref(), cfg, &mut out_dev2, &x_dev, &p_dev, n as u32, k_blocks as u32,
        )
    }.expect("v2 launch");

    unsafe {
        module.q6k_gemv_dp4a_kpar8(
            stream.as_ref(), cfg_kpar, &mut out_dev_kpar, &x_dev, &p_dev, n as u32, k_blocks as u32,
        )
    }.expect("v3_kpar launch");

    let result1    = out_dev.to_host_vec(&stream).expect("download v1");
    let result2    = out_dev2.to_host_vec(&stream).expect("download v2");
    let result_kpar = out_dev_kpar.to_host_vec(&stream).expect("download kpar");

    let max_err1    = result1.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let max_err2    = result2.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let max_err_kpar = result_kpar.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);

    if max_err1 < 1e-4 {
        println!("oxide-gemv-q6k v1 test 1 (q_full=32->weight=0): PASSED (max_err={:.2e})", max_err1);
    } else {
        eprintln!("oxide-gemv-q6k v1 test 1 FAILED (max_err={:.4}, result[0]={})", max_err1, result1[0]);
        std::process::exit(1);
    }
    if max_err2 < 1e-4 {
        println!("oxide-gemv-q6k v2 test 1 (q_full=32->weight=0): PASSED (max_err={:.2e})", max_err2);
    } else {
        eprintln!("oxide-gemv-q6k v2 test 1 FAILED (max_err={:.4}, result[0]={})", max_err2, result2[0]);
        std::process::exit(1);
    }
    if max_err_kpar < 1e-4 {
        println!("oxide-gemv-q6k v3_kpar test 1 (q_full=32->weight=0): PASSED (max_err={:.2e})", max_err_kpar);
    } else {
        eprintln!("oxide-gemv-q6k v3_kpar test 1 FAILED (max_err={:.4}, result[0]={})", max_err_kpar, result_kpar[0]);
        std::process::exit(1);
    }

    let diff12 = result1.iter().zip(result2.iter()).map(|(a,b)| (a-b).abs()).fold(0.0_f32, f32::max);
    if diff12 < 1e-4 {
        println!("oxide-gemv-q6k v1/v2 test 1 agreement: PASSED (max_diff={:.2e})", diff12);
    } else {
        eprintln!("oxide-gemv-q6k v1/v2 test 1 DISAGREEMENT (max_diff={:.4})", diff12);
        std::process::exit(1);
    }
    let diff_kpar1 = result2.iter().zip(result_kpar.iter()).map(|(a,b)| (a-b).abs()).fold(0.0_f32, f32::max);
    if diff_kpar1 < 1e-4 {
        println!("oxide-gemv-q6k v2/kpar test 1 agreement: PASSED (max_diff={:.2e})", diff_kpar1);
    } else {
        eprintln!("oxide-gemv-q6k v2/kpar test 1 DISAGREEMENT (max_diff={:.4})", diff_kpar1);
        std::process::exit(1);
    }

    // -- Test 2: d=1.0, scale=2, q_full=33 -> weight=2.0, sum=512.0 ----------
    // q_full=33 = 0x21: lo nibble = 1, hi 2-bits = 2
    //   ql: all nibbles = 1 -> ql byte = 0x11 (lo nibble = 1, hi nibble = 1)
    //   qh: all pairs = 2 -> qh byte = 0xAA (same as test 1)
    //   scale=2: bias-128 -> 2+128=130=0x82
    // weight = d * sc * (q6 - 32) = 1 * 2 * (33 - 32) = 2.0
    // Expected: 256 elements x 2.0 = 512.0
    let mut packed_host2 = vec![0u32; packed_u32s];
    for row in 0..n {
        for blk in 0..k_blocks {
            let base = (row * k_blocks + blk) * 53;
            packed_host2[base] = 1.0_f32.to_bits();
            for w in 0..4usize {
                packed_host2[base + 1 + w] = 0x82828282_u32; // scale=2 -> 2+128=130=0x82
            }
            for w in 0..32usize {
                packed_host2[base + 5 + w] = 0x11111111_u32; // ql: all nibbles = 1
            }
            for w in 0..16usize {
                packed_host2[base + 37 + w] = 0xAAAAAAAA_u32; // qh: all pairs = 2
            }
        }
    }
    p_dev.copy_from_host(&stream, &packed_host2).expect("re-upload");

    let zeros = vec![0.0_f32; n];
    out_dev.copy_from_host(&stream, &zeros).expect("zero out");
    out_dev2.copy_from_host(&stream, &zeros).expect("zero out2");
    out_dev_kpar.copy_from_host(&stream, &zeros).expect("zero out_kpar");

    unsafe {
        module.q6k_gemv_dp4a_base(
            stream.as_ref(), cfg, &mut out_dev, &x_dev, &p_dev, n as u32, k_blocks as u32,
        )
    }.expect("v1 launch 2");

    unsafe {
        module.q6k_gemv_dp4a(
            stream.as_ref(), cfg, &mut out_dev2, &x_dev, &p_dev, n as u32, k_blocks as u32,
        )
    }.expect("v2 launch 2");

    unsafe {
        module.q6k_gemv_dp4a_kpar8(
            stream.as_ref(), cfg_kpar, &mut out_dev_kpar, &x_dev, &p_dev, n as u32, k_blocks as u32,
        )
    }.expect("v3_kpar launch 2");

    let result1b    = out_dev.to_host_vec(&stream).expect("download v1 t2");
    let result2b    = out_dev2.to_host_vec(&stream).expect("download v2 t2");
    let result_kparb = out_dev_kpar.to_host_vec(&stream).expect("download kpar t2");
    let expected2   = 512.0_f32;

    let max_err1b    = result1b.iter().map(|v| (v - expected2).abs()).fold(0.0_f32, f32::max);
    let max_err2b    = result2b.iter().map(|v| (v - expected2).abs()).fold(0.0_f32, f32::max);
    let max_err_kparb = result_kparb.iter().map(|v| (v - expected2).abs()).fold(0.0_f32, f32::max);

    if max_err1b < 1.0 {
        println!(
            "oxide-gemv-q6k v1 test 2 (d=1,sc=2,q_full=33): PASSED (expected={}, max_err={:.2e})",
            expected2, max_err1b
        );
    } else {
        eprintln!(
            "oxide-gemv-q6k v1 test 2 FAILED (expected={}, max_err={:.4}, result[0]={})",
            expected2, max_err1b, result1b[0]
        );
        std::process::exit(1);
    }
    if max_err2b < 1.0 {
        println!(
            "oxide-gemv-q6k v2 test 2 (d=1,sc=2,q_full=33): PASSED (expected={}, max_err={:.2e})",
            expected2, max_err2b
        );
    } else {
        eprintln!(
            "oxide-gemv-q6k v2 test 2 FAILED (expected={}, max_err={:.4}, result[0]={})",
            expected2, max_err2b, result2b[0]
        );
        std::process::exit(1);
    }
    if max_err_kparb < 1.0 {
        println!(
            "oxide-gemv-q6k v3_kpar test 2 (d=1,sc=2,q_full=33): PASSED (expected={}, max_err={:.2e})",
            expected2, max_err_kparb
        );
    } else {
        eprintln!(
            "oxide-gemv-q6k v3_kpar test 2 FAILED (expected={}, max_err={:.4}, result[0]={})",
            expected2, max_err_kparb, result_kparb[0]
        );
        std::process::exit(1);
    }

    let diff12b = result1b.iter().zip(result2b.iter()).map(|(a,b)| (a-b).abs()).fold(0.0_f32, f32::max);
    if diff12b < 1.0 {
        println!("oxide-gemv-q6k v1/v2 test 2 agreement: PASSED (max_diff={:.2e})", diff12b);
    } else {
        eprintln!("oxide-gemv-q6k v1/v2 test 2 DISAGREEMENT (max_diff={:.4})", diff12b);
        std::process::exit(1);
    }
    let diff_kpar2 = result2b.iter().zip(result_kparb.iter()).map(|(a,b)| (a-b).abs()).fold(0.0_f32, f32::max);
    if diff_kpar2 < 1.0 {
        println!("oxide-gemv-q6k v2/kpar test 2 agreement: PASSED (max_diff={:.2e})", diff_kpar2);
    } else {
        eprintln!("oxide-gemv-q6k v2/kpar test 2 DISAGREEMENT (max_diff={:.4})", diff_kpar2);
        std::process::exit(1);
    }

    // -- Test 3 (kpar multi-block): k_blocks=16 exercises all 8 warps ---------
    // Each warp handles 2 blocks (16 / 8 = 2). d=1, scale=2, q_full=33.
    // Expected: 256 x 2.0 x 16 = 8192.0
    {
        let kb3: usize = 16;
        let k3 = kb3 * 256;
        let x3_host: Vec<f32> = vec![1.0_f32; k3];
        let packed3_u32s = n * kb3 * 53;
        let mut packed3_host = vec![0u32; packed3_u32s];
        for row in 0..n {
            for blk in 0..kb3 {
                let base = (row * kb3 + blk) * 53;
                packed3_host[base] = 1.0_f32.to_bits();
                for w in 0..4usize { packed3_host[base + 1 + w] = 0x82828282_u32; }
                for w in 0..32usize { packed3_host[base + 5 + w] = 0x11111111_u32; }
                for w in 0..16usize { packed3_host[base + 37 + w] = 0xAAAAAAAA_u32; }
            }
        }
        let x3_dev   = DeviceBuffer::from_host(&stream, &x3_host).expect("upload x3");
        let p3_dev   = DeviceBuffer::from_host(&stream, &packed3_host).expect("upload packed3");
        let mut o3_v2   = DeviceBuffer::<f32>::zeroed(&stream, n).expect("alloc o3_v2");
        let mut o3_kpar = DeviceBuffer::<f32>::zeroed(&stream, n).expect("alloc o3_kpar");

        let cfg3 = LaunchConfig {
            grid_dim:  (((n + WARPS_PER_BLOCK as usize - 1) / WARPS_PER_BLOCK as usize) as u32, 1, 1),
            block_dim: (WARPS_PER_BLOCK * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg3_kpar = LaunchConfig {
            grid_dim:  (n as u32, 1, 1),
            block_dim: (WARPS_PER_BLOCK_KPAR * 32, 1, 1),
            shared_mem_bytes: WARPS_PER_BLOCK_KPAR * 4,
        };

        unsafe {
            module.q6k_gemv_dp4a(
                stream.as_ref(), cfg3, &mut o3_v2, &x3_dev, &p3_dev, n as u32, kb3 as u32,
            )
        }.expect("v2 launch t3");
        unsafe {
            module.q6k_gemv_dp4a_kpar8(
                stream.as_ref(), cfg3_kpar, &mut o3_kpar, &x3_dev, &p3_dev, n as u32, kb3 as u32,
            )
        }.expect("v3_kpar launch t3");

        let r3_v2   = o3_v2.to_host_vec(&stream).expect("download v2 t3");
        let r3_kpar = o3_kpar.to_host_vec(&stream).expect("download kpar t3");
        let expected3 = 8192.0_f32;

        let max_err3_v2   = r3_v2.iter().map(|v| (v - expected3).abs()).fold(0.0_f32, f32::max);
        let max_err3_kpar = r3_kpar.iter().map(|v| (v - expected3).abs()).fold(0.0_f32, f32::max);

        if max_err3_v2 < 1.0 {
            println!(
                "oxide-gemv-q6k v2 test 3 (k_blocks=16): PASSED (expected={}, max_err={:.2e})",
                expected3, max_err3_v2
            );
        } else {
            eprintln!(
                "oxide-gemv-q6k v2 test 3 FAILED (expected={}, max_err={:.4}, result[0]={})",
                expected3, max_err3_v2, r3_v2[0]
            );
            std::process::exit(1);
        }
        if max_err3_kpar < 1.0 {
            println!(
                "oxide-gemv-q6k v3_kpar test 3 (k_blocks=16): PASSED (expected={}, max_err={:.2e})",
                expected3, max_err3_kpar
            );
        } else {
            eprintln!(
                "oxide-gemv-q6k v3_kpar test 3 FAILED (expected={}, max_err={:.4}, result[0]={})",
                expected3, max_err3_kpar, r3_kpar[0]
            );
            std::process::exit(1);
        }
        let diff3 = r3_v2.iter().zip(r3_kpar.iter()).map(|(a,b)| (a-b).abs()).fold(0.0_f32, f32::max);
        if diff3 < 1.0 {
            println!("oxide-gemv-q6k v2/kpar test 3 agreement (k_blocks=16): PASSED (max_diff={:.2e})", diff3);
        } else {
            eprintln!("oxide-gemv-q6k v2/kpar test 3 DISAGREEMENT (max_diff={:.4})", diff3);
            std::process::exit(1);
        }
    }

    // -- Test 4: Lean-verified kpar8_db twin vs the EXACT-ORDER CPU oracle ----
    // Random data, bitwise equality required (the kpar8 discipline: same fp
    // op sequence -- steps, block order, butterfly, thread-0 sequential sum).
    {
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u32 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };
        let oracle = |x: &[f32], packed: &[u32], n: usize, k_blocks: usize| -> Vec<f32> {
            let mut out = vec![0.0_f32; n];
            for row in 0..n {
                let mut partials = [0.0_f32; 8];
                for w in 0..8usize {
                    let mut lane_acc = [0.0_f32; 32];
                    let mut blk_a = w;
                    while blk_a < k_blocks {
                        // block A then block A+8 (skipped when invalid)
                        for blk in [blk_a, blk_a + 8] {
                            if blk >= k_blocks {
                                continue;
                            }
                            let base = (row * k_blocks + blk) * 53;
                            let d = f32::from_bits(packed[base]);
                            for lane in 0..32usize {
                                for s in 0..8usize {
                                    let within = s * 32 + lane;
                                    let group = within / 16;
                                    let sc_byte =
                                        (packed[base + 1 + group / 4] >> ((group % 4) * 8)) & 0xFF;
                                    let sc = sc_byte as f32 - 128.0;
                                    let half = within / 128;
                                    let sub = (within % 128) / 32;
                                    let l = within % 32;
                                    let ql_byte_idx = half * 64 + l + (sub % 2) * 32;
                                    let ql_byte = (packed[base + 5 + ql_byte_idx / 4]
                                        >> ((ql_byte_idx % 4) * 8))
                                        & 0xFF;
                                    let lo = (ql_byte >> ((sub / 2) * 4)) & 0xF;
                                    let qh_byte_idx = half * 32 + l;
                                    let qh_byte = (packed[base + 37 + qh_byte_idx / 4]
                                        >> ((qh_byte_idx % 4) * 8))
                                        & 0xFF;
                                    let hi = (qh_byte >> (sub * 2)) & 0x3;
                                    let q6 = lo | (hi << 4);
                                    let v = (q6 as f32) - 32.0;
                                    let f5 = d * sc;
                                    let f5 = f5 * v;
                                    lane_acc[lane] = f5.mul_add(x[blk * 256 + within], lane_acc[lane]);
                                }
                            }
                        }
                        blk_a += 16;
                    }
                    // 5-step xor butterfly over the evolving acc
                    let mut acc = lane_acc;
                    for delta in [16usize, 8, 4, 2, 1] {
                        let mut next = [0.0_f32; 32];
                        for l in 0..32usize {
                            next[l] = acc[l] + acc[l ^ delta];
                        }
                        acc = next;
                    }
                    partials[w] = acc[0];
                }
                let mut sum = 0.0_f32;
                for p in partials {
                    sum = sum + p;
                }
                out[row] = sum;
            }
            out
        };

        let n4: usize = 48;
        for &kb4 in &[16usize, 17, 5, 23] {
            let k4 = kb4 * 256;
            let x4: Vec<f32> = (0..k4)
                .map(|_| f32::from_bits(0x3F80_0000u32 | (next_u32() >> 9)))
                .collect();
            // d f16-exact (like real GGUF), scales/ql/qh fully random.
            let mut packed4 = vec![0u32; n4 * kb4 * 53];
            for row in 0..n4 {
                for blk in 0..kb4 {
                    let base = (row * kb4 + blk) * 53;
                    // d f16-exact (like real GGUF): multiples of 0.25 in
                    // [0.25, 1.75] are exactly representable in f16.
                    let d = 0.25 * ((next_u32() % 7) as f32) + 0.25;
                    packed4[base] = d.to_bits();
                    for w in 0..4usize {
                        packed4[base + 1 + w] = next_u32();
                    }
                    for w in 0..32usize {
                        packed4[base + 5 + w] = next_u32();
                    }
                    for w in 0..16usize {
                        packed4[base + 37 + w] = next_u32();
                    }
                }
            }
            // d already f16-exact at generation (multiples of 0.25).

            let expected = oracle(&x4, &packed4, n4, kb4);

            let x4_dev = DeviceBuffer::from_host(&stream, &x4).expect("upload x4");
            let p4_dev = DeviceBuffer::from_host(&stream, &packed4).expect("upload packed4");
            let mut o4 = DeviceBuffer::<f32>::zeroed(&stream, n4).expect("alloc o4");

            let cfg4 = LaunchConfig1D::new(n4 as u32, 256, 0);
            let prep4 = module.prepare_q6k_gemv_kpar8_db_verified(cfg4).expect("prepare t4");
            module
                .q6k_gemv_kpar8_db_verified(
                    stream.as_ref(),
                    &prep4,
                    &mut o4,
                    &x4_dev,
                    &p4_dev,
                    n4 as u32,
                    kb4 as u32,
                )
                .expect("verified kpar8_db launch t4");

            let got = o4.to_host_vec(&stream).expect("download t4");
            let mut mismatches = 0usize;
            let mut first = String::new();
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                if g.to_bits() != e.to_bits() {
                    mismatches += 1;
                    if mismatches == 1 {
                        first = format!("row {i}: got {} ({:08x}) expected {} ({:08x})", g, g.to_bits(), e, e.to_bits());
                    }
                }
            }
            if mismatches == 0 {
                println!(
                    "oxide-gemv-q6k test 4 (verified kpar8_db, k_blocks={kb4}): PASSED (bitwise vs exact-order oracle, n={n4})"
                );
            } else {
                eprintln!(
                    "oxide-gemv-q6k test 4 FAILED (k_blocks={kb4}): {mismatches}/{n4} rows differ; first: {first}"
                );
                std::process::exit(1);
            }
        }

        // -- Test 5: mbarrier-handoff variant -- same gates as test 4
        // (bitwise vs the exact-order oracle) PLUS a repeat-stress loop
        // (a handoff race is nondeterministic: one launch is not
        // evidence; 256 relaunches on fresh random data per shape) and a
        // direct bit-identity check vs the verified twin on the same
        // device data (the mbarrier replaces only the synchronization).
        let n5: usize = 48;
        for &kb5 in &[16usize, 17, 5, 23] {
            let k5 = kb5 * 256;
            let x5: Vec<f32> = (0..k5)
                .map(|_| f32::from_bits(0x3F80_0000u32 | (next_u32() >> 9)))
                .collect();
            let mut packed5 = vec![0u32; n5 * kb5 * 53];
            for row in 0..n5 {
                for blk in 0..kb5 {
                    let base = (row * kb5 + blk) * 53;
                    let d = 0.25 * ((next_u32() % 7) as f32) + 0.25;
                    packed5[base] = d.to_bits();
                    for w in 0..4usize {
                        packed5[base + 1 + w] = next_u32();
                    }
                    for w in 0..32usize {
                        packed5[base + 5 + w] = next_u32();
                    }
                    for w in 0..16usize {
                        packed5[base + 37 + w] = next_u32();
                    }
                }
            }

            let expected5 = oracle(&x5, &packed5, n5, kb5);

            let mut x5_dev = DeviceBuffer::from_host(&stream, &x5).expect("upload x5");
            let mut p5_dev = DeviceBuffer::from_host(&stream, &packed5).expect("upload packed5");
            let mut o5 = DeviceBuffer::<f32>::zeroed(&stream, n5).expect("alloc o5");
            let mut o5_ref = DeviceBuffer::<f32>::zeroed(&stream, n5).expect("alloc o5_ref");

            let cfg5 = LaunchConfig1D::new(n5 as u32, 256, 0);
            let prep5 = module.prepare_q6k_gemv_kpar8_db_mbar(cfg5).expect("prepare t5");
            let prep5_ref = module
                .prepare_q6k_gemv_kpar8_db_verified(cfg5)
                .expect("prepare t5 ref");
            module
                .q6k_gemv_kpar8_db_mbar(
                    stream.as_ref(),
                    &prep5,
                    &mut o5,
                    &x5_dev,
                    &p5_dev,
                    n5 as u32,
                    kb5 as u32,
                )
                .expect("mbar kpar8_db launch t5");
            module
                .q6k_gemv_kpar8_db_verified(
                    stream.as_ref(),
                    &prep5_ref,
                    &mut o5_ref,
                    &x5_dev,
                    &p5_dev,
                    n5 as u32,
                    kb5 as u32,
                )
                .expect("verified kpar8_db launch t5 ref");

            let got5 = o5.to_host_vec(&stream).expect("download t5");
            let got5_ref = o5_ref.to_host_vec(&stream).expect("download t5 ref");
            let mut mismatches = 0usize;
            let mut first = String::new();
            for (i, (&g, &e)) in got5.iter().zip(expected5.iter()).enumerate() {
                if g.to_bits() != e.to_bits() {
                    mismatches += 1;
                    if mismatches == 1 {
                        first = format!(
                            "row {i}: got {} ({:08x}) expected {} ({:08x})",
                            g,
                            g.to_bits(),
                            e,
                            e.to_bits()
                        );
                    }
                }
            }
            if mismatches > 0 {
                eprintln!(
                    "oxide-gemv-q6k test 5 FAILED (mbar, k_blocks={kb5}): {mismatches}/{n5} rows differ vs oracle; first: {first}"
                );
                std::process::exit(1);
            }
            let mut diff_ref = 0usize;
            for (_i, (&g, &r)) in got5.iter().zip(got5_ref.iter()).enumerate() {
                if g.to_bits() != r.to_bits() {
                    diff_ref += 1;
                }
            }
            if diff_ref > 0 {
                eprintln!(
                    "oxide-gemv-q6k test 5 FAILED (mbar vs verified twin, k_blocks={kb5}): {diff_ref}/{n5} rows differ"
                );
                std::process::exit(1);
            }
            println!(
                "oxide-gemv-q6k test 5 (mbar kpar8_db, k_blocks={kb5}): PASSED (bitwise vs oracle AND vs the verified twin, n={n5})"
            );

            // Repeat-stress: fresh random data each launch, bitwise vs the
            // oracle every time (a handoff race corrupts PARTS reads --
            // nondeterministic wrong sums; one-shot passes are not
            // evidence). 256 launches per shape.
            const STRESS: usize = 256;
            let mut stress_packed = vec![0u32; n5 * kb5 * 53];
            for it in 0..STRESS {
                let x_s: Vec<f32> = (0..k5)
                    .map(|_| f32::from_bits(0x3F80_0000u32 | (next_u32() >> 9)))
                    .collect();
                for row in 0..n5 {
                    for blk in 0..kb5 {
                        let base = (row * kb5 + blk) * 53;
                        let d = 0.25 * ((next_u32() % 7) as f32) + 0.25;
                        stress_packed[base] = d.to_bits();
                        for w in 0..4usize {
                            stress_packed[base + 1 + w] = next_u32();
                        }
                        for w in 0..32usize {
                            stress_packed[base + 5 + w] = next_u32();
                        }
                        for w in 0..16usize {
                            stress_packed[base + 37 + w] = next_u32();
                        }
                    }
                }
                x5_dev.copy_from_host(&stream, &x_s).expect("stress x upload");
                p5_dev.copy_from_host(&stream, &stress_packed).expect("stress packed upload");
                module
                    .q6k_gemv_kpar8_db_mbar(
                        stream.as_ref(),
                        &prep5,
                        &mut o5,
                        &x5_dev,
                        &p5_dev,
                        n5 as u32,
                        kb5 as u32,
                    )
                    .expect("mbar stress launch");
                let got = o5.to_host_vec(&stream).expect("stress download");
                let exp = oracle(&x_s, &stress_packed, n5, kb5);
                let mut bad = 0usize;
                for (&g, &e) in got.iter().zip(exp.iter()) {
                    if g.to_bits() != e.to_bits() {
                        bad += 1;
                    }
                }
                if bad > 0 {
                    eprintln!(
                        "oxide-gemv-q6k test 5 STRESS FAILED (mbar, k_blocks={kb5}, iter {it}): {bad}/{n5} rows differ -- handoff race suspected"
                    );
                    std::process::exit(1);
                }
            }
            println!(
                "oxide-gemv-q6k test 5 stress (mbar, k_blocks={kb5}): PASSED ({STRESS} relaunches, bitwise vs oracle)"
            );
        }
        // -- Test 6: Lean-verified db_batch twin vs the EXACT-ORDER CPU
        // oracle (per row: the m=1 oracle on that row's x slice -- the
        // batch kernel is per-row bit-identical to the per-row db GEMV).
        {
            let n6: usize = 48;
            for &kb6 in &[16usize, 17, 5] {
                let k6 = kb6 * 256;
                for &m6 in &[1usize, 2, 5, 16] {
                    // x is [m, k] row-major; each row random.
                    let x6: Vec<f32> = (0..m6 * k6)
                        .map(|_| f32::from_bits(0x3F80_0000u32 | (next_u32() >> 9)))
                        .collect();
                    let mut packed6 = vec![0u32; n6 * kb6 * 53];
                    for row in 0..n6 {
                        for blk in 0..kb6 {
                            let base = (row * kb6 + blk) * 53;
                            let d = 0.25 * ((next_u32() % 7) as f32) + 0.25;
                            packed6[base] = d.to_bits();
                            for w in 0..4usize {
                                packed6[base + 1 + w] = next_u32();
                            }
                            for w in 0..32usize {
                                packed6[base + 5 + w] = next_u32();
                            }
                            for w in 0..16usize {
                                packed6[base + 37 + w] = next_u32();
                            }
                        }
                    }

                    // Per-row oracle: the m=1 exact-order oracle on row
                    // r's x slice, collected into the [m, n] output.
                    let mut expected = vec![0.0_f32; m6 * n6];
                    for r in 0..m6 {
                        let row_out = oracle(&x6[r * k6..], &packed6, n6, kb6);
                        expected[r * n6..(r + 1) * n6].copy_from_slice(&row_out);
                    }

                    let x6_dev = DeviceBuffer::from_host(&stream, &x6).expect("upload x6");
                    let p6_dev = DeviceBuffer::from_host(&stream, &packed6).expect("upload p6");
                    // 16-row-padded out (the twin's linear out contract:
                    // out.len >= 16*n; rows >= m stay zero).
                    let mut o6 = DeviceBuffer::<f32>::zeroed(&stream, 16 * n6)
                        .expect("alloc o6");

                    let cfg6 = LaunchConfig1D::new(n6 as u32, 256, 0);
                    let prep6 = module
                        .prepare_q6k_gemv_kpar8_db_batch_verified(cfg6)
                        .expect("prepare t6");
                    module
                        .q6k_gemv_kpar8_db_batch_verified(
                            stream.as_ref(),
                            &prep6,
                            &mut o6,
                            &x6_dev,
                            &p6_dev,
                            n6 as u32,
                            kb6 as u32,
                            m6 as u32,
                        )
                        .expect("verified db_batch launch t6");

                    let got = o6.to_host_vec(&stream).expect("download t6");
                    let mut mismatches = 0usize;
                    let mut first = String::new();
                    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                        if g.to_bits() != e.to_bits() {
                            mismatches += 1;
                            if mismatches == 1 {
                                first = format!(
                                    "idx {i}: got {} ({:08x}) expected {} ({:08x})",
                                    g,
                                    g.to_bits(),
                                    e,
                                    e.to_bits()
                                );
                            }
                        }
                    }
                    if mismatches == 0 {
                        println!(
                            "oxide-gemv-q6k test 6 (verified db_batch, k_blocks={kb6}, m={m6}): \
                             PASSED (bitwise vs exact-order oracle, n={n6})"
                        );
                    } else {
                        eprintln!(
                            "oxide-gemv-q6k test 6 FAILED (k_blocks={kb6}, m={m6}): \
                             {mismatches}/{} outputs differ; first: {first}",
                            m6 * n6
                        );
                        std::process::exit(1);
                    }
                }
            }
        }
        // -- Test 7: Lean-verified moe twin vs the EXACT-ORDER CPU oracle
        // (per slot: the m=1 oracle on the selected expert's blob slice
        // and that slot's x row -- bit-identical per (slot, neuron) to a
        // per-expert db launch on the same blob bytes).
        {
            let n_rows7: usize = 48;
            let out_stride7: usize = 64; // > n_rows (the h_pad class)
            for &kb7 in &[16usize, 5] {
                let k7 = kb7 * 256;
                let n_experts7: usize = 4;
                for &n_slots7 in &[1usize, 3, 16] {
                    // sel: random expert ids (some repeats -- multiple
                    // slots may select the same expert).
                    let sel7: Vec<u32> = (0..n_slots7)
                        .map(|_| next_u32() % n_experts7 as u32)
                        .collect();
                    // x is [n_slots, k] (x_row_stride == k, the production
                    // staging contract).
                    let x7: Vec<f32> = (0..n_slots7 * k7)
                        .map(|_| f32::from_bits(0x3F80_0000u32 | (next_u32() >> 9)))
                        .collect();
                    // blob: [n_experts, n_rows, kb, 53].
                    let blob_u32s = n_experts7 * n_rows7 * kb7 * 53;
                    let mut blob7 = vec![0u32; blob_u32s];
                    for g in 0..blob_u32s {
                        blob7[g] = next_u32();
                    }
                    for e in 0..n_experts7 {
                        for row in 0..n_rows7 {
                            let base = ((e * n_rows7 + row) * kb7) * 53;
                            let d = 0.25 * ((next_u32() % 7) as f32) + 0.25;
                            blob7[base] = d.to_bits();
                        }
                    }

                    let mut expected = vec![0.0_f32; n_slots7 * out_stride7];
                    for slot in 0..n_slots7 {
                        let e = sel7[slot] as usize;
                        let row_out = oracle(
                            &x7[slot * k7..],
                            &blob7[e * n_rows7 * kb7 * 53..],
                            n_rows7,
                            kb7,
                        );
                        expected[slot * out_stride7..slot * out_stride7 + n_rows7]
                            .copy_from_slice(&row_out);
                    }

                    let x7_dev = DeviceBuffer::from_host(&stream, &x7).expect("upload x7");
                    let s7_dev = DeviceBuffer::from_host(&stream, &sel7).expect("upload sel7");
                    let b7_dev = DeviceBuffer::from_host(&stream, &blob7).expect("upload blob7");
                    let mut o7 = DeviceBuffer::<f32>::zeroed(&stream, n_slots7 * out_stride7)
                        .expect("alloc o7");

                    let cfg7 = LaunchConfig2D::new(
                        (n_slots7 as u32, n_rows7 as u32),
                        (256, 1),
                        0,
                    );
                    let prep7 = module
                        .prepare_q6k_gemv_kpar8_moe_verified(cfg7)
                        .expect("prepare t7");
                    module
                        .q6k_gemv_kpar8_moe_verified(
                            stream.as_ref(),
                            &prep7,
                            &mut o7,
                            &s7_dev,
                            &x7_dev,
                            &b7_dev,
                            n_rows7 as u32,
                            kb7 as u32,
                            k7 as u32,
                            out_stride7 as u32,
                            n_slots7 as u32,
                            n_experts7 as u32,
                            (n_rows7 * kb7 * 53) as u32,
                            (kb7 * 53) as u32,
                        )
                        .expect("verified moe launch t7");

                    let got = o7.to_host_vec(&stream).expect("download t7");
                    let mut mismatches = 0usize;
                    let mut first = String::new();
                    for slot in 0..n_slots7 {
                        for row in 0..n_rows7 {
                            let i = slot * out_stride7 + row;
                            let (g, e) = (got[i], expected[i]);
                            if g.to_bits() != e.to_bits() {
                                mismatches += 1;
                                if mismatches == 1 {
                                    first = format!(
                                        "slot {slot} row {row}: got {} ({:08x}) \
                                         expected {} ({:08x})",
                                        g,
                                        g.to_bits(),
                                        e,
                                        e.to_bits()
                                    );
                                }
                            }
                        }
                    }
                    if mismatches == 0 {
                        println!(
                            "oxide-gemv-q6k test 7 (verified moe, k_blocks={kb7}, \
                             n_slots={n_slots7}): PASSED (bitwise vs exact-order oracle, \
                             n_rows={n_rows7}, experts={n_experts7})"
                        );
                    } else {
                        eprintln!(
                            "oxide-gemv-q6k test 7 FAILED (k_blocks={kb7}, \
                             n_slots={n_slots7}): {mismatches} outputs differ; first: {first}"
                        );
                        std::process::exit(1);
                    }
                }
            }
        }

    }

    println!("oxide-gemv-q6k: all tests PASSED");
}
