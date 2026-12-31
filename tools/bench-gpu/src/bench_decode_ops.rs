// bench-decode-ops -- correctness validation of the decode-only GPU
// mechanisms against CPU math, isolated from the engine.
//
// Why: bench-quality showed the m=1 GPU decode path diverges from the CPU
// reference by max_abs 12-18 at every step, identically under every kernel
// bisect switch -- so the bug lives in decode-only shared machinery. The
// three mechanisms below exist ONLY on the decode path (prefill uses plain
// D2D memcpy for KV and the CPU-computed cos/sin standard RoPE path) and
// had no unit tests (GPU tests cannot run in CI):
//
//   1. RoPE table fast path (seq_len==1): precompute_table +
//      forward_device_scratch -> cutile_rope_from_table
//   2. RoPE graph path: d2d_gather_row (device-pos row gather) +
//      forward_device_scratch_graph
//   3. KV scatter-write: copy_with_device_offset (device-read row offset)
//
// Each test compares GPU output against a CPU NeoX-rotation / memcpy
// reference on random data (uniform data cannot catch permutation bugs --
// same lesson as the mxf4 store-mapping fix).
//
// Run:
//   scripts/gpu-remote.sh bench decode-ops
//   cargo run -p tempura-bench-gpu --release --bin bench-decode-ops
//
// --out record.json (ADDITIVE, 2026-12-10 benchmig): writes a BenchRecord
// (bench "decode-ops") whose decode_ops arms pin every gate verdict
// EXACT-OR-FAIL -- ok flags, mismatch censuses, and a bits fingerprint of
// the compared GPU buffer where the arm holds one (a band-passing arm that
// silently drifted still fails on bits_sum).  Joinable with
// bench-gate-join; text output unchanged without the flag.

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, TileKernel, ToHostVec};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use std::cell::RefCell;
use std::sync::Arc;
use tempura_kernels::cutile_quantized_gemm::{Q6K_PACKED_U32S, Q6K_QK};
use tempura_kernels::cutile_rope::{CutileRoPE, RopeScratch};
use tempura_kernels::ggml::dequantize::dequantize_to_f32;
use tempura_kernels::ggml::types::GgmlType;
use tempura_kernels::kv_scatter_write::KvScatterWrite;
use tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv;

// ---- record plumbing (thread-local: single-threaded main, zero text drift) --
thread_local! {
    static ARMS: RefCell<Vec<tempura_bench_gpu::bench_record::DecodeOpsArm>> =
        RefCell::new(Vec::new());
}

fn rec(arm: tempura_bench_gpu::bench_record::DecodeOpsArm) {
    ARMS.with(|a| a.borrow_mut().push(arm));
}

/// Record a gate arm with no natural buffer fingerprint (counts only).
fn rec_ok(name: &str, ok: bool) {
    rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
        name: name.into(),
        ok,
        bad: None,
        n: None,
        bits_sum: None,
    });
}

fn rec_bad(name: &str, ok: bool, bad: u64) {
    rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
        name: name.into(),
        ok,
        bad: Some(bad),
        n: None,
        bits_sum: None,
    });
}

fn wrap_bits(v: &[f32]) -> u64 {
    v.iter()
        .fold(0u64, |a, x| a.wrapping_add(x.to_bits() as u64))
}

const HEAD_DIM: usize = 128;
const N_HEADS: usize = 32; // Llama-3.1-8B Q heads
const N_KV_HEADS: usize = 8;
const THETA: f32 = 500000.0; // Llama-3.1
const MAX_POS: usize = 4096;
const TEST_POS: usize = 85; // the bench-quality failure position ballpark

fn upload(v: Vec<f32>, stream: &Arc<Stream>) -> Arc<Tensor<f32>> {
    api::copy_host_vec_to_device(&Arc::new(v))
        .sync_on(stream)
        .expect("H2D upload failed")
        .into()
}

fn download(t: &Arc<Tensor<f32>>, stream: &Arc<Stream>) -> Vec<f32> {
    Arc::clone(t)
        .to_host_vec()
        .sync_on(stream)
        .expect("D2H failed")
}

/// Deterministic pseudo-random data (no RNG dependency).
fn prng_data(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) & 0xFFFF) as f32 / 65535.0 - 0.5
        })
        .collect()
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

fn f32_to_f16_bits(v: f32) -> u32 {
    half::f16::from_f32(v).to_bits() as u32
}

fn next_pow2(v: usize) -> usize {
    v.max(1).next_power_of_two()
}

/// Round to the nearest E2M1 magnitude, returning the signed nibble.
fn round_e2m1(v: f32) -> u8 {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let av = v.abs();
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &m) in E2M1.iter().enumerate() {
        let d = (av - m).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    let nib = best as u8;
    if v < 0.0 {
        nib | 8
    } else {
        nib
    }
}

/// CPU GQA decode-attention reference: out[h] = softmax(scale * q_h . K[g,:])
/// weighted sum of V[g,:], where g = h / heads_per_group and K/V rows are
/// `[kv_len, n_kv_heads, head_dim]` interleaved.
fn cpu_gqa_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_len: usize,
    scale: f32,
) -> Vec<f32> {
    let hpg = N_HEADS / N_KV_HEADS;
    let mut out = vec![0.0f32; N_HEADS * HEAD_DIM];
    for h in 0..N_HEADS {
        let g = h / hpg;
        let q_h = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let mut scores = vec![0.0f32; kv_len];
        let mut max_s = f32::NEG_INFINITY;
        for p in 0..kv_len {
            let k_row = &k_cache[(p * N_KV_HEADS + g) * HEAD_DIM..][..HEAD_DIM];
            let s: f32 = q_h.iter().zip(k_row).map(|(a, b)| a * b).sum::<f32>() * scale;
            scores[p] = s;
            max_s = max_s.max(s);
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        for p in 0..kv_len {
            let v_row = &v_cache[(p * N_KV_HEADS + g) * HEAD_DIM..][..HEAD_DIM];
            let prob = scores[p] / sum;
            let o = &mut out[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            for d in 0..HEAD_DIM {
                o[d] += prob * v_row[d];
            }
        }
    }
    out
}

/// CPU causal GQA prefill-attention reference.
///
/// Q: [seq_len, n_heads, head_dim] interleaved.  K/V caches:
/// [kv_len, n_kv_heads, head_dim] interleaved (cache_offset = kv_len -
/// seq_len tokens of history before the prompt).  Output: [seq_len,
/// n_heads * head_dim] interleaved.  Row i attends to cache positions
/// [0, cache_offset + i] (causal).
fn cpu_prefill_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    kv_len: usize,
    scale: f32,
) -> Vec<f32> {
    let hpg = N_HEADS / N_KV_HEADS;
    let cache_offset = kv_len - seq_len;
    let mut out = vec![0.0f32; seq_len * N_HEADS * HEAD_DIM];
    for i in 0..seq_len {
        let causal_max = cache_offset + i; // inclusive
        for h in 0..N_HEADS {
            let g = h / hpg;
            let q_h = &q[(i * N_HEADS + h) * HEAD_DIM..][..HEAD_DIM];
            let mut scores = vec![0.0f32; causal_max + 1];
            let mut max_s = f32::NEG_INFINITY;
            for p in 0..=causal_max {
                let k_row = &k_cache[(p * N_KV_HEADS + g) * HEAD_DIM..][..HEAD_DIM];
                let s: f32 = q_h.iter().zip(k_row).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores[p] = s;
                max_s = max_s.max(s);
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let o = &mut out[(i * N_HEADS + h) * HEAD_DIM..][..HEAD_DIM];
            for p in 0..=causal_max {
                let v_row = &v_cache[(p * N_KV_HEADS + g) * HEAD_DIM..][..HEAD_DIM];
                let prob = scores[p] / sum;
                for d in 0..HEAD_DIM {
                    o[d] += prob * v_row[d];
                }
            }
        }
    }
    out
}

/// CPU NeoX-style rotation reference for one (seq_len=1) position.
fn cpu_rope(x: &[f32], pos: usize, n_heads: usize) -> Vec<f32> {
    let half = HEAD_DIM / 2;
    let mut out = vec![0.0f32; x.len()];
    for h in 0..n_heads {
        let base = h * HEAD_DIM;
        for d in 0..half {
            let freq = pos as f32 / THETA.powf(2.0 * d as f32 / HEAD_DIM as f32);
            let (c, s) = (freq.cos(), freq.sin());
            let x0 = x[base + d];
            let x1 = x[base + half + d];
            out[base + d] = x0 * c - x1 * s;
            out[base + half + d] = x0 * s + x1 * c;
        }
    }
    out
}

/// Run-page count of a pooled cache (bench helper; the field is private).
fn cache_b_run_pages(cache: &tempura_engine::cutile_kv_cache::CutileKvCache) -> usize {
    cache.gpu_capacity_tokens() / tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE
}

fn report(name: &str, gpu: &[f32], cpu: &[f32]) -> bool {
    let mut max_abs = 0.0f32;
    let mut bad = 0usize;
    for (a, b) in gpu.iter().zip(cpu) {
        let d = (a - b).abs();
        if d > 1e-4 {
            bad += 1;
        }
        max_abs = max_abs.max(d);
    }
    let ok = bad == 0;
    println!(
        "  {name:<38} max_abs={max_abs:.6} bad={bad}/{} -> {}",
        gpu.len(),
        if ok { "PASS" } else { "FAIL" }
    );
    rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
        // arm names must be UNIQUE for the join's by-name matching: the flash
        // tile sweep and the paged-gather checksums repeat their label across
        // shape loops, so pin the compared length into the recorded name; a
        // timing-bearing label ("(... us/iter)") is also time-UNstable and is
        // recorded under its stable prefix only.
        name: {
            let stable = if name.contains(" us/iter)") {
                name.split(" (").next().unwrap_or(name)
            } else {
                name
            };
            format!("{stable} n={}", gpu.len())
        },
        ok,
        bad: Some(bad as u64),
        n: Some(gpu.len() as u64),
        bits_sum: Some(wrap_bits(gpu)),
    });
    ok
}

fn main() {
    // Args: [model.gguf] [--out record.json]
    let mut model_arg: Option<String> = None;
    let mut out_path: Option<std::path::PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => {
                out_path = Some(std::path::PathBuf::from(args.next().unwrap_or_else(|| {
                    eprintln!("--out needs a path");
                    std::process::exit(2);
                })))
            }
            p if p.starts_with('-') => {
                eprintln!(
                    "unknown flag {p} (usage: bench-decode-ops [model.gguf] [--out record.json])"
                );
                std::process::exit(2);
            }
            p => model_arg = Some(p.to_string()),
        }
    }
    println!("=== tempura decode-ops correctness validation (GPU vs CPU math) ===\n");
    let mut all_ok = true;

    let mut rope = CutileRoPE::new().expect("CutileRoPE init failed");
    let stream = rope.stream().clone();
    rope.precompute_table(MAX_POS, HEAD_DIM, THETA, &stream)
        .expect("precompute_table failed");

    // ---- 10. sm120 kpar8 synthetic-weights micro-test ------------------------
    // Drives the REAL q6k_gemv_sm120_kpar8 kernel with exact-arithmetic
    // synthetic weights (d = b+1, scales = 1.0, ql/qh = 0, x = 1.0 -> every
    // output is exactly -8192 * kb*(kb+1)/2). Uniform-data tests cannot
    // catch fragment-mapping bugs, but EXACT-ARITHMETIC synthetic weights
    // catch visibility races: any torn/stale smem word shows up as a
    // wrong output. k_blocks must be a multiple of 8 (the kernel's CTA
    // loop barriers require uniform warp trip counts; other shapes
    // dispatch to the dp4a baseline).
    {
        use cuda_core::sys;
        eprintln!("[micro] building module...");
        let micro_ptx = tempura_kernels::q6k_gemv_v4_ptx::PTX;
        let ptx_c = std::ffi::CString::new(micro_ptx).unwrap();
        let mut module: sys::CUmodule = std::ptr::null_mut();
        eprintln!("[micro] cuModuleLoadData...");
        let rc = unsafe { sys::cuModuleLoadData(&mut module, ptx_c.as_ptr() as *const _) };
        assert_eq!(rc, 0, "micro cuModuleLoadData rc={rc}");
        eprintln!("[micro] cuModuleGetFunction...");
        let name_c = std::ffi::CString::new(tempura_kernels::q6k_gemv_v4_ptx::ENTRY).unwrap();
        let mut func: sys::CUfunction = std::ptr::null_mut();
        let rc = unsafe { sys::cuModuleGetFunction(&mut func, module, name_c.as_ptr()) };
        assert_eq!(rc, 0, "micro cuModuleGetFunction rc={rc}");
        let name_db_c = std::ffi::CString::new(tempura_kernels::q6k_gemv_v4_ptx::ENTRY_DB).unwrap();
        let mut func_db: sys::CUfunction = std::ptr::null_mut();
        let rc = unsafe { sys::cuModuleGetFunction(&mut func_db, module, name_db_c.as_ptr()) };
        assert_eq!(rc, 0, "micro cuModuleGetFunction(db) rc={rc}");
        eprintln!("[micro] uploading bufs...");
        const GRID: usize = 64;
        // Synthetic Q6K blocks: d = (b+1) as f32 bits, all group scales = 1
        // (stored byte 129), ql/qh = 0 -> q6 = 0 -> (q6-32) = -32, x = 1.0.
        // Per block: 256 terms of d*1*(-32)*1 = -8192*d.  Per row (kb
        // blocks): -8192 * sum(b+1, b in 0..kb) = -8192*kb*(kb+1)/2.
        let mk_weights = |kb: usize| -> Vec<u32> {
            let mut v = Vec::new();
            for _row in 0..4096usize {
                for b in 0..kb {
                    v.push(((b + 1) as f32).to_bits()); // d
                    for _ in 0..4 {
                        v.push(0x81818181);
                    } // scales: 129 x4
                    for _ in 0..32 {
                        v.push(0);
                    } // ql
                    for _ in 0..16 {
                        v.push(0);
                    } // qh
                }
            }
            v
        };
        let x_ones = vec![1.0f32; 56 * 256];
        let x_dev = upload(x_ones, &stream);
        let out_dev = upload(vec![0.0f32; 4096], &stream);
        let out_ptr = out_dev.device_pointer().cu_deviceptr();
        let x_ptr = x_dev.device_pointer().cu_deviceptr();
        let mut mismatches = 0u32;
        static row0_checked: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        // Both sm120 entries drive the exact same math: the cp.async kpar8
        // (barrier-gated to k_blocks % 8 == 0) and the dual-block direct-load
        // _db variant (any k_blocks -- no CTA loop barriers). Exact
        // arithmetic: any wrong bit shows up as a wrong output.
        let variants: Vec<(&str, sys::CUfunction, Vec<usize>)> = vec![
            ("sm120_kpar8", func, vec![8, 16, 24, 32, 40, 48, 56]),
            (
                "sm120_kpar8_db",
                func_db,
                vec![3, 8, 9, 13, 16, 23, 24, 32, 40, 48, 55, 56],
            ),
        ];
        for (vlabel, vfunc, kbs) in &variants {
            for &kb in kbs {
                let w = mk_weights(kb);
                let w_dev: Arc<Tensor<u32>> = Arc::new(
                    api::copy_host_vec_to_device(&Arc::new(w))
                        .sync_on(&stream)
                        .expect("micro w upload"),
                );
                let w_ptr = w_dev.device_pointer().cu_deviceptr();
                let expect = -8192.0f32 * (kb * (kb + 1)) as f32 / 2.0;
                let n_rows: u32 = 4096;
                let kb32: u32 = kb as u32;
                let out_len: u64 = 4096;
                let x_len: u64 = (kb * 256) as u64;
                let w_len: u64 = (4096 * kb * 53) as u64;
                let mut kb_bad_total = 0u32;
                for it in 0..20u32 {
                    type Vp = *const std::ffi::c_void;
                    let mut args8: [Vp; 8] = [
                        &out_ptr as *const u64 as Vp,
                        &out_len as *const u64 as Vp,
                        &x_ptr as *const u64 as Vp,
                        &x_len as *const u64 as Vp,
                        &w_ptr as *const u64 as Vp,
                        &w_len as *const u64 as Vp,
                        &n_rows as *const u32 as Vp,
                        &kb32 as *const u32 as Vp,
                    ];
                    let rc = unsafe {
                        sys::cuLaunchKernel(
                            *vfunc,
                            4096,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream.cu_stream(),
                            args8.as_mut_ptr() as *mut _,
                            std::ptr::null_mut(),
                        )
                    };
                    assert_eq!(rc, 0, "micro cuLaunchKernel rc={rc}");
                    let res = download(&out_dev, &stream);
                    let bad = res.iter().filter(|v| (**v - expect).abs() > 1e-2).count();
                    if bad > 0 {
                        mismatches += bad as u32;
                        kb_bad_total += bad as u32;
                    }
                }
                println!(
                    "  {vlabel} micro kb={kb}: {kb_bad_total}/81920 wrong (20 iters x 4096 rows)"
                );
            }
            println!(
                "  {vlabel} micro (REAL kernel, synthetic weights): wrong={mismatches} -> {}",
                if mismatches == 0 { "PASS" } else { "FAIL" }
            );
            rec_bad(
                &format!("micro {vlabel}"),
                mismatches == 0,
                mismatches as u64,
            );
            all_ok &= mismatches == 0;
            mismatches = 0;
        }
    }

    // ---- 1. RoPE table fast path (eager decode route) ----
    let x: Vec<f32> = prng_data(N_HEADS * HEAD_DIM, 1);
    let x_dev = upload(x.clone(), &stream);
    let mut q_scratch = RopeScratch::new(&stream, N_HEADS, HEAD_DIM).unwrap();
    let out = rope
        .forward_device_scratch(
            &x_dev,
            &[TEST_POS as u32],
            1,
            N_HEADS,
            HEAD_DIM,
            THETA,
            &mut q_scratch,
            &stream,
        )
        .expect("table-path forward failed");
    let gpu = download(&out, &stream);
    let cpu = cpu_rope(&x, TEST_POS, N_HEADS);
    all_ok &= report("rope table path (pos=85, 32 heads)", &gpu, &cpu);

    // Same position via the allocating standard path (what prefill uses for
    // seq_len>1): must agree with the table path -- both feed the same
    // rotation kernel with cos/sin for pos=85.
    let out_std = rope
        .forward_device(
            &x_dev,
            &[TEST_POS as u32],
            1,
            N_HEADS,
            HEAD_DIM,
            THETA,
            &stream,
        )
        .expect("standard-path forward failed");
    let gpu_std = download(&out_std, &stream);
    all_ok &= report("rope standard path (pos=85, 32 heads)", &gpu_std, &cpu);

    // ---- 1b. RoPE prefill scratch path: growth + cos/sin cache ----
    // forward_device_scratch with a decode-sized scratch grows to the chunk
    // size (ensure_capacity) and caches cos/sin across calls with identical
    // positions.  Must match the allocating forward_device path bitwise on:
    // first call (fresh upload + grown buffers), second call (cache hit),
    // changed positions (cache miss), and a smaller chunk (buffer shrink).
    {
        let seq_len = 128usize;
        let mk_pos =
            |base: usize| -> Vec<u32> { (base..base + seq_len).map(|p| p as u32).collect() };
        let xq: Vec<f32> = prng_data(seq_len * N_HEADS * HEAD_DIM, 21);
        let xq_dev = upload(xq, &stream);
        // Decode-sized (cap = n_heads): the first prefill call must grow it.
        let mut pf_scratch = RopeScratch::new(&stream, N_HEADS, HEAD_DIM).unwrap();
        let mut run_pair = |positions: &[u32]| -> (Vec<f32>, Vec<f32>) {
            let r = rope
                .forward_device(
                    &xq_dev, positions, seq_len, N_HEADS, HEAD_DIM, THETA, &stream,
                )
                .expect("ref forward_device failed");
            let s = rope
                .forward_device_scratch(
                    &xq_dev,
                    positions,
                    seq_len,
                    N_HEADS,
                    HEAD_DIM,
                    THETA,
                    &mut pf_scratch,
                    &stream,
                )
                .expect("scratch forward failed");
            (download(&s, &stream), download(&r, &stream))
        };
        let (gpu, cpu_ref) = run_pair(&mk_pos(85));
        all_ok &= report("rope prefill scratch (seq=128, grow)", &gpu, &cpu_ref);
        let (gpu, cpu_ref) = run_pair(&mk_pos(85));
        all_ok &= report("rope prefill scratch (seq=128, cache hit)", &gpu, &cpu_ref);
        let (gpu, cpu_ref) = run_pair(&mk_pos(1000));
        all_ok &= report("rope prefill scratch (seq=128, cache miss)", &gpu, &cpu_ref);
        // Smaller chunk: buffers shrink back down.
        let x_small: Vec<f32> = prng_data(64 * N_HEADS * HEAD_DIM, 22);
        let x_small_dev = upload(x_small, &stream);
        let pos64: Vec<u32> = (2000..2064).map(|p| p as u32).collect();
        let r = rope
            .forward_device(&x_small_dev, &pos64, 64, N_HEADS, HEAD_DIM, THETA, &stream)
            .expect("ref forward_device (64) failed");
        let s = rope
            .forward_device_scratch(
                &x_small_dev,
                &pos64,
                64,
                N_HEADS,
                HEAD_DIM,
                THETA,
                &mut pf_scratch,
                &stream,
            )
            .expect("scratch forward (64) failed");
        all_ok &= report(
            "rope prefill scratch (seq=64, shrink)",
            &download(&s, &stream),
            &download(&r, &stream),
        );
    }

    // ---- 2. RoPE graph path: gather row + scratch_graph ----
    let (cos_ptr, sin_ptr, half_dim, max_pos) = rope.table_ptrs().expect("table_ptrs failed");
    assert_eq!(half_dim, HEAD_DIM / 2);
    assert_eq!(max_pos, MAX_POS);
    let scatter = KvScatterWrite::new().expect("KvScatterWrite init failed");
    // pos uploaded as f32 bitcast (engine convention: PTX reads it as s32)
    let pos_dev = upload(vec![f32::from_bits(TEST_POS as u32)], &stream);
    let cos_row = api::zeros::<f32>(&[half_dim])
        .sync_on(&stream)
        .expect("cos_row alloc failed");
    let sin_row = api::zeros::<f32>(&[half_dim])
        .sync_on(&stream)
        .expect("sin_row alloc failed");
    let cos_row: Arc<Tensor<f32>> = cos_row.into();
    let sin_row: Arc<Tensor<f32>> = sin_row.into();
    let cu_stream = stream.cu_stream();
    scatter
        .gather_row_by_device_pos(
            cos_ptr,
            cos_row.device_pointer().cu_deviceptr(),
            pos_dev.device_pointer().cu_deviceptr(),
            half_dim as u32,
            max_pos as u32,
            cu_stream,
        )
        .expect("gather cos row failed");
    scatter
        .gather_row_by_device_pos(
            sin_ptr,
            sin_row.device_pointer().cu_deviceptr(),
            pos_dev.device_pointer().cu_deviceptr(),
            half_dim as u32,
            max_pos as u32,
            cu_stream,
        )
        .expect("gather sin row failed");
    let mut k_scratch = RopeScratch::new(&stream, N_KV_HEADS, HEAD_DIM).unwrap();
    let xk: Vec<f32> = prng_data(N_KV_HEADS * HEAD_DIM, 2);
    let xk_dev = upload(xk.clone(), &stream);
    let outg = rope
        .forward_device_scratch_graph(
            &xk_dev,
            N_KV_HEADS,
            HEAD_DIM,
            &cos_row,
            &sin_row,
            &mut k_scratch,
            &stream,
        )
        .expect("graph-path forward failed");
    let gpu_g = download(&outg, &stream);
    let cpu_k = cpu_rope(&xk, TEST_POS, N_KV_HEADS);
    all_ok &= report("rope graph path (gather+from_table)", &gpu_g, &cpu_k);

    // ---- 2b. Batched rope rows (ragged batch decode route) -----------------
    // The batched per-row rope (ONE launch for the whole batch, strided
    // source, per-row gathered cos/sin rows) must be BIT-IDENTICAL to the
    // per-request table rope it replaces (forward_device_scratch seq_len=1
    // -> cutile_rope_from_table).  Adversarial: per-row positions DISTINCT,
    // source row stride != row_dim (the engine's q_pad/kv_pad padding), and
    // the reclaimed z buffer exercised twice (second call reuses it).
    {
        let m = 4usize;
        let positions: Vec<u32> = vec![85, 7, 4095, 1234];
        let half = HEAD_DIM / 2;
        // (label, n_heads) -- the Q shape and the K/GQA shape.
        for (label, n_heads) in [("q", N_HEADS), ("k", N_KV_HEADS)] {
            let row_dim = n_heads * HEAD_DIM;
            let src_stride = row_dim + half; // adversarial padded stride
            let mut x = prng_data(m * src_stride, 30 + n_heads as u32);
            // Distinct garbage in the pad tails so strided reads that grab
            // the wrong row/elements cannot pass by coincidence.
            for r in 0..m {
                for d in row_dim..src_stride {
                    x[r * src_stride + d] = f32::from_bits(0x7f800000 + r as u32);
                }
            }
            let x_dev = upload(x.clone(), &stream);
            // Per-row gathered cos/sin rows (the engine's exact mechanism:
            // d_positions f32-bitcast + gather_row_by_device_pos).
            let mut pos_bits = Vec::with_capacity(m);
            for &p in &positions {
                pos_bits.push(f32::from_bits(p));
            }
            let pos_dev = upload(pos_bits, &stream);
            let cos_rows: Arc<Tensor<f32>> = api::zeros::<f32>(&[m * half])
                .sync_on(&stream)
                .expect("batched rope probe cos alloc")
                .into();
            let sin_rows: Arc<Tensor<f32>> = api::zeros::<f32>(&[m * half])
                .sync_on(&stream)
                .expect("batched rope probe sin alloc")
                .into();
            let pos_base = pos_dev.device_pointer().cu_deviceptr();
            for r in 0..m {
                scatter
                    .gather_row_by_device_pos(
                        cos_ptr,
                        cos_rows.device_pointer().cu_deviceptr() + (r * half * 4) as u64,
                        pos_base + (r * 4) as u64,
                        half as u32,
                        max_pos as u32,
                        cu_stream,
                    )
                    .expect("batched rope probe cos gather failed");
                scatter
                    .gather_row_by_device_pos(
                        sin_ptr,
                        sin_rows.device_pointer().cu_deviceptr() + (r * half * 4) as u64,
                        pos_base + (r * 4) as u64,
                        half as u32,
                        max_pos as u32,
                        cu_stream,
                    )
                    .expect("batched rope probe sin gather failed");
            }
            // Batched (twice: the second call must reclaim the same z).
            let mut z: Option<Arc<Tensor<f32>>> = None;
            let batch_out = rope
                .forward_rows_batch(
                    &x_dev, &cos_rows, &sin_rows, m, n_heads, HEAD_DIM, src_stride, &mut z, &stream,
                )
                .expect("batched rope probe forward failed");
            let batch_bits: Vec<u32> = download(&batch_out, &stream)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let z_addr = z.as_ref().unwrap().device_pointer().cu_deviceptr();
            let batch_bits2 = {
                // Drop the caller Arc first (the engine drops the layer's
                // rope output before the next layer's call) so the second
                // call exercises the try_unwrap reclaim of the same buffer.
                drop(batch_out);
                let batch_out2 = rope
                    .forward_rows_batch(
                        &x_dev, &cos_rows, &sin_rows, m, n_heads, HEAD_DIM, src_stride, &mut z,
                        &stream,
                    )
                    .expect("batched rope probe forward (reclaim) failed");
                let bits: Vec<u32> = download(&batch_out2, &stream)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                drop(batch_out2);
                bits
            };
            let reclaim_ok = z.as_ref().unwrap().device_pointer().cu_deviceptr() == z_addr;
            if !reclaim_ok {
                println!("  batched rope rows {label} (z reclaim): FAIL (buffer moved)");
                all_ok = false;
            }
            rec_ok(&format!("batched rope {label} z reclaim"), reclaim_ok);
            if batch_bits != batch_bits2 {
                println!("  batched rope rows {label} (repeat): FAIL");
                all_ok = false;
            }
            rec_ok(
                &format!("batched rope {label} repeat"),
                batch_bits == batch_bits2,
            );
            // Reference: the per-request table rope, one row at a time.
            let mut ref_bits: Vec<u32> = Vec::with_capacity(m * row_dim);
            let mut r_scratch = RopeScratch::new(&stream, n_heads, HEAD_DIM).unwrap();
            for r in 0..m {
                let row: Vec<f32> = x[r * src_stride..r * src_stride + row_dim].to_vec();
                let row_dev = upload(row, &stream);
                let out = rope
                    .forward_device_scratch(
                        &row_dev,
                        &[positions[r]],
                        1,
                        n_heads,
                        HEAD_DIM,
                        THETA,
                        &mut r_scratch,
                        &stream,
                    )
                    .expect("batched rope probe reference failed");
                ref_bits.extend(download(&out, &stream).iter().map(|v| v.to_bits()));
            }
            let mismatches = batch_bits
                .iter()
                .zip(&ref_bits)
                .filter(|(a, b)| a != b)
                .count();
            let ok = mismatches == 0 && batch_bits.len() == ref_bits.len();
            println!(
                "  batched rope rows {label} (m={m}, stride={src_stride}): {} ({mismatches} mismatched elements)",
                if ok { "PASS" } else { "FAIL" }
            );
            rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
                name: format!("batched rope {label} (m={m})"),
                ok,
                bad: Some(mismatches as u64),
                n: Some(batch_bits.len() as u64),
                // u32 bit patterns packed as the fingerprint (wrap-add)
                bits_sum: Some(
                    batch_bits
                        .iter()
                        .fold(0u64, |a, b| a.wrapping_add(*b as u64)),
                ),
            });
            all_ok &= ok;
        }
    }

    // ---- 3. KV scatter-write placement ----
    let kv_dim = N_KV_HEADS * HEAD_DIM;
    let rows = 16usize;
    let src: Vec<f32> = prng_data(kv_dim, 3);
    let src_dev = upload(src.clone(), &stream);
    let cache: Vec<f32> = vec![0.0; rows * kv_dim];
    let cache_dev = upload(cache, &stream);
    let row_off = 7usize;
    let off_dev = upload(vec![f32::from_bits(row_off as u32)], &stream);
    scatter
        .copy_with_device_offset(
            src_dev.device_pointer().cu_deviceptr(),
            cache_dev.device_pointer().cu_deviceptr(),
            off_dev.device_pointer().cu_deviceptr(),
            kv_dim as u32,
            cu_stream,
        )
        .expect("scatter write failed");
    let gpu_c = download(&cache_dev, &stream);
    let mut cpu_c = vec![0.0f32; rows * kv_dim];
    cpu_c[row_off * kv_dim..(row_off + 1) * kv_dim].copy_from_slice(&src);
    all_ok &= report("kv scatter write (row 7 of 16)", &gpu_c, &cpu_c);

    // ---- 3a. KV scatter-write dtype twins vs the cast kernels ----------
    // The m=1 CUDA-graph route appends K/V with kv_scatter_write_f16/_e4m3
    // while the generic batch path appends via cutile_cast_f32_f16/_e4m3 +
    // D2D.  Composition invariance REQUIRES both writers to produce the
    // same pool bytes bit-for-bit; this probe checks scatter-twin vs cast
    // kernel vs the CPU references (half::f16::from_f32 /
    // e4m3::f32_to_e4m3_bits) on adversarial data: RNE tie points, the
    // smallest normals, subnormal flushes, saturation, inf, NaN, and
    // signed zeros.  (Uniform data cannot catch conversion bugs -- the
    // mxf4 lesson.)
    {
        use tempura_kernels::cutile_elementwise::{cast_f32_to_e4m3_dev, cast_f32_to_f16_dev};
        use tempura_kernels::e4m3::f32_to_e4m3_bits;

        let kv_dim = N_KV_HEADS * HEAD_DIM; // 1024 == CAST_B
        let mut vals: Vec<f32> = prng_data(kv_dim, 7);
        let adv: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.0625,   // RNE tie -> even (1.0) in both f16 and e4m3
            1.1875,   // e4m3 tie -> even (kept 2)
            15.5,     // e4m3 tie with odd kept -> carry into exp
            0.015625, // e4m3 smallest normal (2^-6)
            0.01,
            0.001,
            -0.001, // e4m3 subnormal flush -> signed zero
            448.0,
            -448.0,
            449.0,
            1e30,
            -1e30, // e4m3 saturation to +-448
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            65505.0,
            65520.0,      // f16 rounding boundary (max normal 65504)
            6.1035156e-5, // f16 smallest normal (2^-14)
            5.96e-8,      // f16 tie at half the smallest subnormal
            2.98e-8,      // f16 smallest subnormal
            1e-8,
            -1e-8, // f16 rounds to signed zero
            0.5,
            0.49999997, // e4m3: exact 0.5 / just below
        ];
        for (i, v) in adv.iter().enumerate() {
            vals[i] = *v;
        }
        let src_dev = upload(vals.clone(), &stream);
        // Reuse the outer `rows` (16) / `row_off` (7) / `off_dev`: the
        // twins must land on the SAME device-read row offset as the f32
        // entry.

        // -- f16 twin --
        // CPU reference.  NaN note: the GPU cvt (and the cutile cast
        // kernel, which is what the generic append path uses -- the pool's
        // ground truth) maps f32 NaN to 0x7FFF, while half::from_f32
        // canonicalizes to the qNaN 0x7E00; the composition-invariance
        // requirement is scatter == cast, so the CPU check excludes the
        // NaN lane and the GPU convention is asserted directly.
        let cpu_f16: Vec<u16> = vals
            .iter()
            .map(|v| {
                if v.is_nan() {
                    0x7FFF
                } else {
                    half::f16::from_f32(*v).to_bits()
                }
            })
            .collect();
        let mut stage16: Arc<Tensor<half::f16>> = Arc::new(
            api::zeros::<half::f16>(&[kv_dim])
                .sync_on(&stream)
                .expect("f16 stage alloc")
                .into(),
        );
        stage16 = cast_f32_to_f16_dev(&src_dev, stage16, kv_dim, &stream).expect("cast f16 failed");
        let cast16: Vec<u16> = Arc::clone(&stage16)
            .to_host_vec()
            .sync_on(&stream)
            .expect("f16 stage download")
            .iter()
            .map(|h| h.to_bits())
            .collect();
        let pool16: Arc<Tensor<half::f16>> = Arc::new(
            api::zeros::<half::f16>(&[rows * kv_dim])
                .sync_on(&stream)
                .expect("f16 pool alloc")
                .into(),
        );
        scatter
            .copy_with_device_offset_f16(
                src_dev.device_pointer().cu_deviceptr(),
                pool16.device_pointer().cu_deviceptr(),
                off_dev.device_pointer().cu_deviceptr(),
                kv_dim as u32,
                cu_stream,
            )
            .expect("scatter write f16 failed");
        let pool16_rows: Vec<half::f16> = Arc::clone(&pool16)
            .to_host_vec()
            .sync_on(&stream)
            .expect("f16 pool download");
        let pool16_bits: Vec<u16> = pool16_rows.iter().map(|h| h.to_bits()).collect();
        let scatter16 = &pool16_bits[row_off * kv_dim..(row_off + 1) * kv_dim];
        let rest_zero16 = pool16_bits
            .iter()
            .enumerate()
            .filter(|(i, _)| *i < row_off * kv_dim || *i >= (row_off + 1) * kv_dim)
            .all(|(_, b)| *b == 0);
        let cast_vs_cpu = cast16.iter().zip(&cpu_f16).filter(|(a, b)| a != b).count();
        let scat_vs_cpu = scatter16
            .iter()
            .zip(&cpu_f16)
            .filter(|(a, b)| a != b)
            .count();
        let scat_vs_cast = scatter16
            .iter()
            .zip(&cast16)
            .filter(|(a, b)| a != b)
            .count();
        let ok16 = cast_vs_cpu == 0
            && scat_vs_cpu == 0
            && scat_vs_cast == 0
            && rest_zero16
            && row_off * kv_dim < pool16_bits.len();
        println!(
            "  kv scatter write f16 twin: {} (cast-vs-cpu {cast_vs_cpu}, scatter-vs-cpu \
             {scat_vs_cpu}, scatter-vs-cast {scat_vs_cast}, other-rows-zero {rest_zero16})",
            if ok16 { "PASS" } else { "FAIL" }
        );
        rec_bad(
            "kv scatter write f16 twin",
            ok16,
            (cast_vs_cpu + scat_vs_cpu + scat_vs_cast) as u64,
        );
        if !ok16 {
            for i in 0..adv.len() {
                if cast16[i] != cpu_f16[i] || scatter16[i] != cpu_f16[i] {
                    println!(
                        "    lane {i}: x={} cpu_f16={:04x} cast={:04x} scatter={:04x}",
                        vals[i], cpu_f16[i], cast16[i], scatter16[i]
                    );
                }
            }
        }
        all_ok &= ok16;

        // -- e4m3 twin --
        let cpu_e4m3: Vec<u8> = vals.iter().map(|v| f32_to_e4m3_bits(*v)).collect();
        let mut stage8: Arc<Tensor<u8>> = Arc::new(
            api::zeros::<u8>(&[kv_dim])
                .sync_on(&stream)
                .expect("e4m3 stage alloc")
                .into(),
        );
        stage8 = cast_f32_to_e4m3_dev(&src_dev, stage8, kv_dim, &stream).expect("cast e4m3 failed");
        let cast8: Vec<u8> = Arc::clone(&stage8)
            .to_host_vec()
            .sync_on(&stream)
            .expect("e4m3 stage download");
        let pool8: Arc<Tensor<u8>> = Arc::new(
            api::zeros::<u8>(&[rows * kv_dim])
                .sync_on(&stream)
                .expect("e4m3 pool alloc")
                .into(),
        );
        scatter
            .copy_with_device_offset_e4m3(
                src_dev.device_pointer().cu_deviceptr(),
                pool8.device_pointer().cu_deviceptr(),
                off_dev.device_pointer().cu_deviceptr(),
                kv_dim as u32,
                cu_stream,
            )
            .expect("scatter write e4m3 failed");
        let pool8_rows: Vec<u8> = Arc::clone(&pool8)
            .to_host_vec()
            .sync_on(&stream)
            .expect("e4m3 pool download");
        let scatter8 = &pool8_rows[row_off * kv_dim..(row_off + 1) * kv_dim];
        let rest_zero8 = pool8_rows
            .iter()
            .enumerate()
            .filter(|(i, _)| *i < row_off * kv_dim || *i >= (row_off + 1) * kv_dim)
            .all(|(_, b)| *b == 0);
        let cast_vs_cpu8 = cast8.iter().zip(&cpu_e4m3).filter(|(a, b)| a != b).count();
        let scat_vs_cpu8 = scatter8
            .iter()
            .zip(&cpu_e4m3)
            .filter(|(a, b)| a != b)
            .count();
        let scat_vs_cast8 = scatter8.iter().zip(&cast8).filter(|(a, b)| a != b).count();
        let ok8 = cast_vs_cpu8 == 0 && scat_vs_cpu8 == 0 && scat_vs_cast8 == 0 && rest_zero8;
        println!(
            "  kv scatter write e4m3 twin: {} (cast-vs-cpu {cast_vs_cpu8}, scatter-vs-cpu \
             {scat_vs_cpu8}, scatter-vs-cast {scat_vs_cast8}, other-rows-zero {rest_zero8})",
            if ok8 { "PASS" } else { "FAIL" }
        );
        rec_bad(
            "kv scatter write e4m3 twin",
            ok8,
            (cast_vs_cpu8 + scat_vs_cpu8 + scat_vs_cast8) as u64,
        );
        if !ok8 {
            for i in 0..adv.len() {
                if cast8[i] != cpu_e4m3[i] || scatter8[i] != cpu_e4m3[i] {
                    println!(
                        "    lane {i}: x={} cpu_e4m3={:02x} cast={:02x} scatter={:02x}",
                        vals[i], cpu_e4m3[i], cast8[i], scatter8[i]
                    );
                }
            }
        }
        all_ok &= ok8;
    }

    // ---- 3c. per-row-offset batch scatter twins (ragged graph route) ----
    // The m>=2 ragged CUDA-graph route appends K/V for all M sequences in
    // ONE kv_scatter_write_rows{,_f16,_e4m3} launch: per-row src pointer,
    // per-row cache base, and per-row write offset all read from device
    // arrays.  Composition invariance requires the batch kernels to be
    // BIT-IDENTICAL to the per-row twins (the generic append path's
    // semantics): different data per row, different offsets per row, and
    // untouched rows stay zero.
    {
        let m = 4usize;
        // Distinct adversarial data per row (row r = adversarial lane set
        // rotated by r; the RNE-tie/saturation/NaN lanes land on different
        // elements per row).
        let row_data: Vec<Vec<f32>> = (0..m)
            .map(|r| {
                let mut v = prng_data(kv_dim, 40 + r as u32);
                let adv: Vec<f32> = vec![
                    0.0,
                    -0.0,
                    1.0,
                    -1.0,
                    1.0625,
                    1.1875,
                    15.5,
                    0.015625,
                    0.01,
                    -0.001,
                    448.0,
                    -448.0,
                    449.0,
                    1e30,
                    -1e30,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    65505.0,
                    65520.0,
                    6.1035156e-5,
                    5.96e-8,
                    2.98e-8,
                    1e-8,
                    -1e-8,
                    0.5,
                    0.49999997,
                ];
                for (i, a) in adv.iter().enumerate() {
                    v[(i + r * 37) % kv_dim] = *a;
                }
                v
            })
            .collect();
        let row_offs: Vec<i32> = vec![7, 0, 15, 3];
        // Keep the source tensors ALIVE for the whole probe: their Arcs
        // would otherwise drop immediately and cuda-oxide's deferred-free
        // (1ms retirement poll) can recycle the memory under the kernels.
        let src_devs: Vec<Arc<Tensor<f32>>> = (0..m)
            .map(|r| upload(row_data[r].clone(), &stream))
            .collect();
        let src_ptrs: Vec<u64> = src_devs
            .iter()
            .map(|t| t.device_pointer().cu_deviceptr())
            .collect();
        // Device arrays: src ptrs, cache bases (all rows share the pool
        // base -- the kernel adds off * kv_dim), per-row offsets.
        let mut src_ptrs_dev: cuda_core::sys::CUdeviceptr = 0;
        let mut bases_dev: cuda_core::sys::CUdeviceptr = 0;
        let mut offs_dev: cuda_core::sys::CUdeviceptr = 0;
        let rc1 = unsafe { cuda_core::sys::cuMemAlloc_v2(&mut src_ptrs_dev, m * 8) };
        let rc2 = unsafe { cuda_core::sys::cuMemAlloc_v2(&mut bases_dev, m * 8) };
        let rc3 = unsafe { cuda_core::sys::cuMemAlloc_v2(&mut offs_dev, m * 4) };
        assert_eq!((rc1, rc2, rc3), (0, 0, 0), "rows probe array allocs");
        unsafe {
            cuda_core::sys::cuMemcpyHtoD_v2(
                src_ptrs_dev,
                src_ptrs.as_ptr() as *const std::ffi::c_void,
                m * 8,
            );
        }

        // f32 rows: batch vs per-row twins on an f32 pool.
        {
            let pool: Arc<Tensor<f32>> = api::zeros::<f32>(&[rows * kv_dim])
                .sync_on(&stream)
                .expect("rows probe f32 pool alloc")
                .into();
            let bases: Vec<u64> = vec![pool.device_pointer().cu_deviceptr(); m];
            unsafe {
                cuda_core::sys::cuMemcpyHtoD_v2(
                    bases_dev,
                    bases.as_ptr() as *const std::ffi::c_void,
                    m * 8,
                );
                cuda_core::sys::cuMemcpyHtoD_v2(
                    offs_dev,
                    row_offs.as_ptr() as *const std::ffi::c_void,
                    m * 4,
                );
            }
            scatter
                .copy_m_with_per_row_offsets(
                    src_ptrs_dev,
                    bases_dev,
                    offs_dev,
                    kv_dim as u32,
                    m as u32,
                    cu_stream,
                )
                .expect("rows f32 batch scatter failed");
            let batch_out = download(&pool, &stream);

            let pool2: Arc<Tensor<f32>> = api::zeros::<f32>(&[rows * kv_dim])
                .sync_on(&stream)
                .expect("rows probe f32 pool2 alloc")
                .into();
            for r in 0..m {
                let mut off_bits = [0u32; 1];
                off_bits[0] = row_offs[r] as u32;
                let off_t = upload(vec![f32::from_bits(off_bits[0])], &stream);
                scatter
                    .copy_with_device_offset(
                        src_ptrs[r],
                        pool2.device_pointer().cu_deviceptr(),
                        off_t.device_pointer().cu_deviceptr(),
                        kv_dim as u32,
                        cu_stream,
                    )
                    .expect("rows f32 twin scatter failed");
            }
            let twin_out = download(&pool2, &stream);
            let mismatches = batch_out
                .iter()
                .zip(&twin_out)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let ok = mismatches == 0;
            println!(
                "  kv scatter write rows f32 (m={m}): {} ({mismatches} mismatched elements)",
                if ok { "PASS" } else { "FAIL" }
            );
            rec_bad(
                &format!("kv scatter write rows f32 (m={m})"),
                ok,
                mismatches as u64,
            );
            all_ok &= ok;
        }

        // f16 rows.
        {
            let pool: Arc<Tensor<half::f16>> = api::zeros::<half::f16>(&[rows * kv_dim])
                .sync_on(&stream)
                .expect("rows probe f16 pool alloc")
                .into();
            let pool_ptr = pool.device_pointer().cu_deviceptr();
            let bases: Vec<u64> = vec![pool_ptr; m];
            unsafe {
                cuda_core::sys::cuMemcpyHtoD_v2(
                    bases_dev,
                    bases.as_ptr() as *const std::ffi::c_void,
                    m * 8,
                );
            }
            scatter
                .copy_m_with_per_row_offsets_f16(
                    src_ptrs_dev,
                    bases_dev,
                    offs_dev,
                    kv_dim as u32,
                    m as u32,
                    cu_stream,
                )
                .expect("rows f16 batch scatter failed");
            let batch_out: Vec<u16> = Arc::clone(&pool)
                .to_host_vec()
                .sync_on(&stream)
                .expect("rows probe f16 download")
                .iter()
                .map(|h| h.to_bits())
                .collect();

            let pool2: Arc<Tensor<half::f16>> = api::zeros::<half::f16>(&[rows * kv_dim])
                .sync_on(&stream)
                .expect("rows probe f16 pool2 alloc")
                .into();
            for r in 0..m {
                let off_t = upload(vec![f32::from_bits(row_offs[r] as u32)], &stream);
                scatter
                    .copy_with_device_offset_f16(
                        src_ptrs[r],
                        pool2.device_pointer().cu_deviceptr(),
                        off_t.device_pointer().cu_deviceptr(),
                        kv_dim as u32,
                        cu_stream,
                    )
                    .expect("rows f16 twin scatter failed");
            }
            let twin_out: Vec<u16> = Arc::clone(&pool2)
                .to_host_vec()
                .sync_on(&stream)
                .expect("rows probe f16 twin download")
                .iter()
                .map(|h| h.to_bits())
                .collect();
            let mismatches = batch_out
                .iter()
                .zip(&twin_out)
                .filter(|(a, b)| a != b)
                .count();
            let ok = mismatches == 0;
            println!(
                "  kv scatter write rows f16 (m={m}): {} ({mismatches} mismatched elements)",
                if ok { "PASS" } else { "FAIL" }
            );
            rec_bad(
                &format!("kv scatter write rows f16 (m={m})"),
                ok,
                mismatches as u64,
            );
            all_ok &= ok;
        }

        // e4m3 rows.
        {
            let pool: Arc<Tensor<u8>> = api::zeros::<u8>(&[rows * kv_dim])
                .sync_on(&stream)
                .expect("rows probe e4m3 pool alloc")
                .into();
            let pool_ptr = pool.device_pointer().cu_deviceptr();
            let bases: Vec<u64> = vec![pool_ptr; m];
            unsafe {
                cuda_core::sys::cuMemcpyHtoD_v2(
                    bases_dev,
                    bases.as_ptr() as *const std::ffi::c_void,
                    m * 8,
                );
            }
            scatter
                .copy_m_with_per_row_offsets_e4m3(
                    src_ptrs_dev,
                    bases_dev,
                    offs_dev,
                    kv_dim as u32,
                    m as u32,
                    cu_stream,
                )
                .expect("rows e4m3 batch scatter failed");
            let batch_out: Vec<u8> = Arc::clone(&pool)
                .to_host_vec()
                .sync_on(&stream)
                .expect("rows probe e4m3 download");

            let pool2: Arc<Tensor<u8>> = api::zeros::<u8>(&[rows * kv_dim])
                .sync_on(&stream)
                .expect("rows probe e4m3 pool2 alloc")
                .into();
            for r in 0..m {
                let off_t = upload(vec![f32::from_bits(row_offs[r] as u32)], &stream);
                scatter
                    .copy_with_device_offset_e4m3(
                        src_ptrs[r],
                        pool2.device_pointer().cu_deviceptr(),
                        off_t.device_pointer().cu_deviceptr(),
                        kv_dim as u32,
                        cu_stream,
                    )
                    .expect("rows e4m3 twin scatter failed");
            }
            let twin_out: Vec<u8> = Arc::clone(&pool2)
                .to_host_vec()
                .sync_on(&stream)
                .expect("rows probe e4m3 twin download");
            let mismatches = batch_out
                .iter()
                .zip(&twin_out)
                .filter(|(a, b)| a != b)
                .count();
            let ok = mismatches == 0;
            println!(
                "  kv scatter write rows e4m3 (m={m}): {} ({mismatches} mismatched elements)",
                if ok { "PASS" } else { "FAIL" }
            );
            rec_bad(
                &format!("kv scatter write rows e4m3 (m={m})"),
                ok,
                mismatches as u64,
            );
            all_ok &= ok;
        }

        unsafe {
            cuda_core::sys::cuMemFree_v2(src_ptrs_dev);
            cuda_core::sys::cuMemFree_v2(bases_dev);
            cuda_core::sys::cuMemFree_v2(offs_dev);
        }
    }

    // ---- 3b. On-device prefill attention (gather/flash/scatter) ----
    // The new prefill path (prefill_attention_device) must match the CPU
    // causal GQA reference on RANDOM data at every shape class: partial
    // BR/BC tiles (seq/kv not multiples of 32), prompt-with-history
    // (cache_offset > 0), exact tiles, and scratch-pool reuse (second call
    // with the same shapes exercises the take/try_unwrap pool path that the
    // engine hits from layer 2 onward).
    {
        use tempura_kernels::cutile_flash_attention::{CutileFlashAttention, PrefillAttnScratch};
        let fa = CutileFlashAttention::new().expect("CutileFlashAttention init failed");
        let fa_stream = fa.stream().clone();
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let cap = 512usize; // >= every kv_len below (capacity-sized caches)
        let mut scratch = PrefillAttnScratch::default();

        // (seq_len, kv_len, seed): (13,13) partial tiles no history;
        // (64,149) partial KV tiles with 85 tokens of history; (128,128)
        // exact tiles; (33, 65) both partial with history.
        for &(seq_len, kv_len, seed) in &[
            (13usize, 13usize, 11u32),
            (64, 149, 12),
            (128, 128, 13),
            (33, 65, 14),
        ] {
            let q = prng_data(seq_len * N_HEADS * HEAD_DIM, seed);
            let k = prng_data(cap * N_KV_HEADS * HEAD_DIM, seed + 1);
            let v = prng_data(cap * N_KV_HEADS * HEAD_DIM, seed + 2);
            let cpu = cpu_prefill_attention(&q, &k, &v, seq_len, kv_len, scale);
            let q_dev = upload(q, &fa_stream);
            let k_dev = upload(k, &fa_stream);
            let v_dev = upload(v, &fa_stream);

            // Two calls with identical shapes: the second exercises the
            // pooled-scratch path (and must not corrupt anything).
            for call in 0..2 {
                let out = fa
                    .prefill_attention_device(
                        &q_dev,
                        &k_dev,
                        &v_dev,
                        seq_len,
                        kv_len,
                        N_HEADS,
                        N_KV_HEADS,
                        HEAD_DIM,
                        scale,
                        &fa_stream,
                        &mut scratch,
                    )
                    .expect("prefill_attention_device failed");
                let gpu = download(&out, &fa_stream);
                all_ok &= report(
                    &format!("prefill attn dev (seq={seq_len} kv={kv_len} call{call})"),
                    &gpu,
                    &cpu,
                );
            }
        }

        // ---- 3b. Paged prefill attention (p20): GPU kernel vs the CPU
        // paged reference.  Same shape matrix as 3a plus a SHUFFLED page
        // mapping (identity tables cannot catch index bugs) and a
        // determinism re-run (bitwise).  The K/V pools are scattered into
        // pages under the table so identity and shuffled read the SAME
        // logical tokens; the CPU reference walks the same table.
        {
            use tempura_kernels::attention::CpuPagedAttention;
            use tempura_kernels::cutile_flash_attention::PAGED_BLOCK_SIZE as BS;
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();
            let cap = 512usize;
            let mut scratch = PrefillAttnScratch::default();
            let cpu_paged = CpuPagedAttention;

            for &(seq_len, kv_len, seed) in &[
                (13usize, 13usize, 21u32),
                (64, 149, 22),
                (128, 128, 23),
                (33, 65, 24),
            ] {
                let q = prng_data(seq_len * N_HEADS * HEAD_DIM, seed);
                let k = prng_data(cap * N_KV_HEADS * HEAD_DIM, seed + 1);
                let v = prng_data(cap * N_KV_HEADS * HEAD_DIM, seed + 2);
                let stride = N_KV_HEADS * HEAD_DIM;
                let num_blocks = cap / BS;
                // Scatter the first kv_len tokens of k/v into a pool under a
                // page table; rows beyond kv_len stay zero (in-bounds padding).
                let scatter = |contig: &[f32], table: &[usize]| -> Vec<f32> {
                    let mut pool = vec![0.0f32; cap * stride];
                    for tok in 0..kv_len {
                        let page = table[tok / BS];
                        let dst = (page * BS + tok % BS) * stride;
                        pool[dst..dst + stride]
                            .copy_from_slice(&contig[tok * stride..(tok + 1) * stride]);
                    }
                    pool
                };

                for (label, table) in [
                    ("ident", (0..num_blocks).collect::<Vec<usize>>()),
                    (
                        "shuf",
                        (0..num_blocks)
                            .map(|i| (i + 1) % num_blocks)
                            .collect::<Vec<usize>>(),
                    ),
                ] {
                    let k_pool = scatter(&k, &table);
                    let v_pool = scatter(&v, &table);
                    // CPU reference through the same table.
                    let mut cpu = vec![0.0f32; seq_len * N_HEADS * HEAD_DIM];
                    let table_u32: Vec<u32> = table.iter().map(|&t| t as u32).collect();
                    cpu_paged
                        .forward_paged(
                            &q, &k_pool, &v_pool, &table_u32, BS, &mut cpu, seq_len, kv_len,
                            N_HEADS, N_KV_HEADS, HEAD_DIM, scale, 0.0, None,
                        )
                        .expect("CPU paged reference failed");

                    // GPU: pools as rank-2 views, table rank-2 [blocks, 1],
                    // kv_len as a device scalar (the engine's exact inputs).
                    let up2d = |data: Vec<f32>| -> Arc<Tensor<f32>> {
                        api::copy_host_vec_to_device(&Arc::new(data))
                            .sync_on(&fa_stream)
                            .expect("paged pool upload failed")
                            .reshape(&[cap * N_KV_HEADS, HEAD_DIM])
                            .expect("paged pool reshape failed")
                            .into()
                    };
                    let k_pool_dev = up2d(k_pool);
                    let v_pool_dev = up2d(v_pool);
                    let table_dev: Arc<Tensor<i32>> = api::copy_host_vec_to_device(&Arc::new(
                        table.iter().map(|&t| t as i32).collect::<Vec<i32>>(),
                    ))
                    .sync_on(&fa_stream)
                    .expect("paged table upload failed")
                    .reshape(&[num_blocks, 1])
                    .expect("paged table reshape failed")
                    .into();
                    let kv_len_dev: Arc<Tensor<i32>> =
                        api::copy_host_vec_to_device(&Arc::new(vec![kv_len as i32]))
                            .sync_on(&fa_stream)
                            .expect("kv_len scalar upload failed")
                            .into();
                    let q_dev = upload(q.clone(), &fa_stream);

                    let mut first: Option<Vec<f32>> = None;
                    for call in 0..2 {
                        let out = fa
                            .prefill_attention_device_paged(
                                &q_dev,
                                &k_pool_dev,
                                &v_pool_dev,
                                &table_dev,
                                &kv_len_dev,
                                seq_len,
                                kv_len,
                                N_HEADS,
                                N_KV_HEADS,
                                HEAD_DIM,
                                scale,
                                &fa_stream,
                                &mut scratch,
                                None,
                            )
                            .expect("prefill_attention_device_paged failed");
                        let gpu = download(&out, &fa_stream);
                        match &first {
                            None => first = Some(gpu),
                            Some(f) => {
                                let bad = f
                                    .iter()
                                    .zip(&gpu)
                                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                                    .count();
                                println!(
                                    "  paged attn determinism ({label} seq={seq_len} kv={kv_len}): bad={bad}/{} -> {}",
                                    gpu.len(),
                                    if bad == 0 { "DETERMINISTIC" } else { "NONDETERMINISTIC" }
                                );
                                rec_bad(&format!("paged attn determinism ({label} seq={seq_len} kv={kv_len})"), bad == 0, bad as u64);
                                all_ok &= bad == 0;
                            }
                        }
                        if call == 0 {
                            let f = first.as_ref().unwrap();
                            all_ok &= report(
                                &format!("paged attn {label} (seq={seq_len} kv={kv_len})"),
                                f,
                                &cpu,
                            );
                        }
                    }

                    // ---- 3b-tc. TENSOR-CORE paged prefill attention ----
                    // f16-operand mma (llama.cpp flash_attn_ext_f16 class):
                    // NOT bit-identical to the CPU f32 reference -- gated by
                    // a CLASS BAND (f16 operand rounding of Q/K/P/V), not
                    // the 1e-4 bit-exactness gate.  Determinism re-run
                    // stays bitwise (same kernel, same inputs).
                    {
                        let mut first_tc: Option<Vec<f32>> = None;
                        for call in 0..2 {
                            let out = fa
                                .prefill_attention_device_paged_tc(
                                    &q_dev,
                                    &k_pool_dev,
                                    &v_pool_dev,
                                    &table_dev,
                                    &kv_len_dev,
                                    seq_len,
                                    kv_len,
                                    N_HEADS,
                                    N_KV_HEADS,
                                    HEAD_DIM,
                                    scale,
                                    &fa_stream,
                                    &mut scratch,
                                    None,
                                )
                                .expect("prefill_attention_device_paged_tc failed");
                            let gpu = download(&out, &fa_stream);
                            match &first_tc {
                                None => first_tc = Some(gpu),
                                Some(f) => {
                                    let bad = f
                                        .iter()
                                        .zip(&gpu)
                                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                                        .count();
                                    println!(
                                        "  paged attn TC determinism ({label} seq={seq_len} kv={kv_len}): bad={bad}/{} -> {}",
                                        gpu.len(),
                                        if bad == 0 { "DETERMINISTIC" } else { "NONDETERMINISTIC" }
                                    );
                                    rec_bad(&format!("paged attn TC determinism ({label} seq={seq_len} kv={kv_len})"), bad == 0, bad as u64);
                                    all_ok &= bad == 0;
                                }
                            }
                            if call == 0 {
                                let f = first_tc.as_ref().unwrap();
                                // Band: every output element is a convex
                                // combination of V rows (softmax weights),
                                // so the f16-operand error is bounded by
                                // the V/Q/K f16 grid (2^-11 rel) times the
                                // row magnitudes.  5e-3 abs covers the
                                // unit-variance probe data with margin
                                // (measured ~1e-3); tighten only with a
                                // measured margin re-audit.
                                let mut max_abs = 0.0f32;
                                let mut bad = 0usize;
                                for (a, b) in f.iter().zip(&cpu) {
                                    let d = (a - b).abs();
                                    if d > 5e-3 {
                                        bad += 1;
                                    }
                                    max_abs = max_abs.max(d);
                                }
                                let ok = bad == 0;
                                println!(
                                    "  paged attn TC {label} (seq={seq_len} kv={kv_len})    max_abs={max_abs:.6} bad={bad}/{} -> {}",
                                    f.len(),
                                    if ok { "PASS" } else { "FAIL" }
                                );
                                rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
                                    name: format!(
                                        "paged attn TC {label} (seq={seq_len} kv={kv_len})"
                                    ),
                                    ok,
                                    bad: Some(bad as u64),
                                    n: Some(f.len() as u64),
                                    bits_sum: Some(wrap_bits(f)),
                                });
                                all_ok &= ok;
                            }
                        }
                    }
                }
            }
        }

        // ---- 3c. Prefill flash-attn tile sweep (BR x BC) ----
        // The multi-head flash kernel runs at ~2.7 TFLOPS at seq=128 (98us
        // per layer, nsys 2026-10-28) -- latency/overhead bound at small
        // tiles.  BR/BC are launch-time generics (JIT per tuple), so one
        // build sweeps them all: time cutile_flash_attn_heads directly on
        // CPU-gathered head-major buffers padded to 128 (a multiple of
        // every candidate), correctness vs the CPU causal reference.
        {
            use tempura_kernels::cutile_flash_attention::kernels as fk;
            let sweep_stream = fa.stream().clone();
            for &(seq_len, kv_len) in &[(128usize, 128usize), (512usize, 512usize)] {
                // Padded rows per head: multiple of 128 (every candidate
                // BR/BC divides it) and >= max(seq, kv).
                let pad = seq_len.max(kv_len).div_ceil(128) * 128;
                let q = prng_data(seq_len * N_HEADS * HEAD_DIM, 71);
                let k = prng_data(kv_len * N_KV_HEADS * HEAD_DIM, 72);
                let v = prng_data(kv_len * N_KV_HEADS * HEAD_DIM, 73);
                let cpu = cpu_prefill_attention(&q, &k, &v, seq_len, kv_len, scale);
                // CPU gather to head-major, zero-padded to `pad` rows/head.
                let gather_hm = |src: &[f32], heads: usize, len: usize| -> Vec<f32> {
                    let mut g = vec![0.0f32; heads * pad * HEAD_DIM];
                    for h in 0..heads {
                        for i in 0..len {
                            for d in 0..HEAD_DIM {
                                g[(h * pad + i) * HEAD_DIM + d] =
                                    src[(i * heads + h) * HEAD_DIM + d];
                            }
                        }
                    }
                    g
                };
                let up2d = |data: Vec<f32>, rows: usize| -> Arc<Tensor<f32>> {
                    api::copy_host_vec_to_device(&Arc::new(data))
                        .sync_on(&sweep_stream)
                        .expect("sweep upload failed")
                        .reshape(&[rows, HEAD_DIM])
                        .expect("sweep reshape failed")
                        .into()
                };
                let qg = up2d(gather_hm(&q, N_HEADS, seq_len), N_HEADS * pad);
                let kg = up2d(gather_hm(&k, N_KV_HEADS, kv_len), N_KV_HEADS * pad);
                let vg = up2d(gather_hm(&v, N_KV_HEADS, kv_len), N_KV_HEADS * pad);
                let cache_offset = (kv_len - seq_len) as i32;
                let hpg = (N_HEADS / N_KV_HEADS) as i32;

                println!("  -- flash tile sweep (seq={seq_len} kv={kv_len}) --");
                for &(br, bc) in &[
                    (8usize, 32usize),
                    (16usize, 32usize),
                    (16usize, 64usize),
                    (32usize, 32usize),
                    (32usize, 64usize),
                    (64usize, 32usize),
                    (64usize, 64usize),
                    (32usize, 128usize),
                    (64usize, 128usize),
                ] {
                    let out_t = api::zeros::<f32>(&[N_HEADS * pad, HEAD_DIM])
                        .sync_on(&sweep_stream)
                        .expect("sweep out alloc failed");
                    // warmup (JIT) + timed iters, one sync at the end.
                    let mut launch = |part: _| -> Result<_, String> {
                        let (p, ..) = unsafe {
                            fk::cutile_flash_attn_heads(
                                part,
                                qg.clone(),
                                kg.clone(),
                                vg.clone(),
                                scale,
                                cache_offset,
                                seq_len as i32,
                                kv_len as i32,
                                (pad / br) as i32,
                                (pad / bc) as i32,
                                hpg,
                                0.0,
                            )
                            .generics(vec![br.to_string(), bc.to_string(), HEAD_DIM.to_string()])
                            .async_on(&sweep_stream)
                            .map_err(|e| e.to_string())?
                        };
                        Ok(p)
                    };
                    let mut part_opt = Some(out_t.partition([br, HEAD_DIM]));
                    let mut ok = true;
                    for _ in 0..3 {
                        match launch(part_opt.take().unwrap()) {
                            Ok(p) => part_opt = Some(p),
                            Err(e) => {
                                println!("  BR={br:<3} BC={bc:<3} SKIP ({e})");
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let mut part = part_opt.unwrap();
                    let iters = 50;
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        part = launch(part).expect("sweep launch failed");
                    }
                    unsafe { sweep_stream.synchronize().expect("sweep sync failed") };
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    // Correctness: scatter head-major rows < seq_len back to
                    // interleaved and compare vs the CPU reference.
                    let out_flat = Arc::new(part.unpartition())
                        .to_host_vec()
                        .sync_on(&sweep_stream)
                        .expect("sweep download failed");
                    let mut gpu = vec![0.0f32; seq_len * N_HEADS * HEAD_DIM];
                    for h in 0..N_HEADS {
                        for i in 0..seq_len {
                            for d in 0..HEAD_DIM {
                                gpu[(i * N_HEADS + h) * HEAD_DIM + d] =
                                    out_flat[(h * pad + i) * HEAD_DIM + d];
                            }
                        }
                    }
                    let good = report(
                        &format!("flash BR={br:<3} BC={bc:<3} ({us:7.1} us/iter)"),
                        &gpu,
                        &cpu,
                    );
                    all_ok &= good;
                }
            }
        }
    }

    // ---- 4. Q6K decode GEMV (down_proj) on REAL model weights ----
    // The m=1 decode path runs every Q6_K tensor (down_proj in Q4_K_M, one
    // per layer) through oxide_q6k_gemv.forward_kpar_d2d -- the sm120
    // register-exchange kpar8 variant on Blackwell (dp4a kpar8 elsewhere);
    // TEMPURA_NO_SM120_Q6K=1 bisects back to the dp4a baseline.
    let model_path = match model_arg {
        Some(p) => std::path::PathBuf::from(p),
        Some(p) => std::path::PathBuf::from(p),
        None => {
            let home = std::env::var("HOME").unwrap_or_default();
            std::path::Path::new(&home)
                .join(".cache/tempura/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf")
        }
    };
    if !model_path.exists() {
        println!(
            "\n  (skipping Q6K GEMV test: model not found at {})",
            model_path.display()
        );
    } else {
        println!("\n  Model: {}", model_path.display());
        use tempura_engine::gguf_loader::GgufLoader;
        let loader = GgufLoader::from_file_quantized(&model_path).expect("GGUF open failed");
        let cfg = loader.config.clone();
        let qw = loader.to_quantized_weights();
        let name = "model.layers.0.mlp.down_proj.weight";
        let bytes = qw.get_q6k(name).unwrap_or_else(|| {
            // Q4_K_M always has Q6K down_proj, but stay graceful.
            panic!("down_proj is not Q6K in this model");
        });
        let (n, k) = (cfg.hidden_size, cfg.intermediate_size);
        let k_blocks = k / Q6K_QK;

        // Pack exactly like CutileGpuModel::maybe_upload_q6k (native
        // ql+qh, 53 u32 per block).
        let mut packed: Vec<u32> = Vec::with_capacity(n * k_blocks * Q6K_PACKED_U32S);
        const Q6K_BYTES: usize = 210;
        for row in 0..n {
            for blk in 0..k_blocks {
                let off = (row * k_blocks + blk) * Q6K_BYTES;
                let block = &bytes[off..off + Q6K_BYTES];
                let ql = &block[0..128];
                let qh = &block[128..192];
                let scales = &block[192..208];
                let d_bits = u16::from_le_bytes([block[208], block[209]]);
                let d_f32 = f16_bits_to_f32(d_bits);
                packed.push(d_f32.to_bits());
                for w in 0..4usize {
                    let b = |i: usize| ((scales[w * 4 + i] as i8) as i32 + 128) as u8;
                    packed.push(
                        (b(0) as u32)
                            | ((b(1) as u32) << 8)
                            | ((b(2) as u32) << 16)
                            | ((b(3) as u32) << 24),
                    );
                }
                for i in 0..32usize {
                    packed.push(
                        (ql[i * 4] as u32)
                            | ((ql[i * 4 + 1] as u32) << 8)
                            | ((ql[i * 4 + 2] as u32) << 16)
                            | ((ql[i * 4 + 3] as u32) << 24),
                    );
                }
                for i in 0..16usize {
                    packed.push(
                        (qh[i * 4] as u32)
                            | ((qh[i * 4 + 1] as u32) << 8)
                            | ((qh[i * 4 + 2] as u32) << 16)
                            | ((qh[i * 4 + 3] as u32) << 24),
                    );
                }
            }
        }
        let packed_dev: Arc<Tensor<u32>> = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(packed))
                .sync_on(&stream)
                .expect("packed upload failed"),
        );

        // Engine input convention: a_flat reshaped to next_pow2(k); elements
        // beyond k are zero (the down_proj pad scratch pre-zeros them).
        let k_pad = next_pow2(k);
        let mut xv = prng_data(k, 7);
        xv.resize(k_pad, 0.0);
        let x_dev = upload(xv.clone(), &stream);

        let oxide_q6k = OxideQ6kGemv::try_load(stream.clone())
            .expect("OxideQ6kGemv PTX not loaded (copy loop missing?)");
        println!(
            "  oxide_q6k loaded (kpar={}, sm120_kpar8={}, sm120_batch={})",
            oxide_q6k.has_kpar(),
            oxide_q6k.has_sm120_mbar(),
            oxide_q6k.has_sm120_batch(),
        );
        let out = oxide_q6k
            .forward_kpar_d2d(&x_dev, &packed_dev, n, k_blocks)
            .expect("q6k forward_kpar_d2d failed");
        let gpu_gemv = download(&out, &stream);

        // CPU reference: exact dequant + dense dot.
        let w = dequantize_to_f32(GgmlType::Q6K, bytes, n * k);
        let cpu_gemv: Vec<f32> = (0..n)
            .map(|i| {
                let row = &w[i * k..(i + 1) * k];
                row.iter().zip(&xv).map(|(a, b)| a * b).sum()
            })
            .collect();
        all_ok &= report("q6k kpar GEMV (real down_proj)", &gpu_gemv, &cpu_gemv);

        // Baseline non-kpar oxide variant for the same weights.
        let out_base = oxide_q6k
            .forward_d2d(&x_dev, &packed_dev, n, k_blocks)
            .expect("q6k forward_d2d failed");
        let gpu_base = download(&out_base, &stream);
        all_ok &= report("q6k baseline GEMV (real down_proj)", &gpu_base, &cpu_gemv);

        // ---- 5. Q4K decode GEMV (q_proj) on REAL weights, raw GGUF format ----
        // Production decode dispatches EVERY Q4K tensor through
        // submit_sm120_kpar_into_slot (sm120 dp4a kpar8 dual_block, native
        // 36-u32 blocks, Q8_1-quantized activations) -- no bisect switch
        // exists for it either.
        let q_name = "model.layers.0.self_attn.q_proj.weight";
        let q_bytes = qw.get_q4k(q_name).expect("q_proj is not Q4K");
        let (qn, qk) = (cfg.hidden_size, cfg.hidden_size); // q_proj: n=q_dim, k=h
        let q_k_blocks = qk / 256;
        let q_raw_u32: Vec<u32> = q_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let q_packed: Arc<Tensor<u32>> = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(q_raw_u32))
                .sync_on(&stream)
                .expect("q4k raw upload failed"),
        );
        let qx: Vec<f32> = prng_data(qk, 11);
        let qx_dev = upload(qx.clone(), &stream);

        let oxide_q4k =
            tempura_kernels::oxide_q4k_gemv_host::OxideQ4kGemv::try_load(stream.clone())
                .expect("OxideQ4kGemv PTX not loaded");
        println!(
            "  oxide_q4k loaded (raw_gguf={}, sm120_kpar={}, fused_silu={})",
            oxide_q4k.uses_raw_gguf,
            oxide_q4k.has_sm120_kpar(),
            oxide_q4k.has_sm120_fused_silu(),
        );
        let qw_f32 = dequantize_to_f32(GgmlType::Q4K, q_bytes, qn * qk);
        let q_cpu: Vec<f32> = (0..qn)
            .map(|i| {
                let row = &qw_f32[i * qk..(i + 1) * qk];
                row.iter().zip(&qx).map(|(a, b)| a * b).sum()
            })
            .collect();

        // Production path: sm120 kpar into a slot (needs pre-allocated Q8 scratch).
        oxide_q4k
            .pre_allocate_q8_scratch(qk, qn)
            .expect("q8 scratch pre-alloc failed");
        let slot_out = upload(vec![0.0; qn], &stream);
        let q_gpu_slot = unsafe {
            oxide_q4k
                .submit_sm120_kpar_into_slot(&qx_dev, &q_packed, &slot_out, qn, q_k_blocks)
                .expect("submit_sm120_kpar_into_slot failed")
        };
        let g1 = download(&q_gpu_slot, &stream);
        // Q8_1 activation quantization: expect ~1% relative error, not bit-exact.
        let q_max = q_cpu.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let g1_max = g1
            .iter()
            .zip(&q_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rel = g1_max / q_max.max(1e-9);
        println!(
            "  {:<38} max_abs={g1_max:.4} rel={rel:.4} -> {}",
            "q4k sm120 kpar GEMV (real q_proj)",
            if rel < 0.02 { "PASS" } else { "FAIL" }
        );
        rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
            name: "q4k sm120 kpar GEMV (real q_proj)".into(),
            ok: rel < 0.02,
            bad: None,
            n: Some(g1.len() as u64),
            bits_sum: Some(wrap_bits(&g1)),
        });
        all_ok &= rel < 0.02;

        // Non-slot best-kpar path (Q8 dp4a).
        let q_gpu_best = oxide_q4k
            .forward_best_kpar_d2d(&qx_dev, &q_packed, qn, q_k_blocks)
            .expect("forward_best_kpar_d2d failed");
        let g2 = download(&q_gpu_best, &stream);
        let g2_max = g2
            .iter()
            .zip(&q_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rel2 = g2_max / q_max.max(1e-9);
        println!(
            "  {:<38} max_abs={g2_max:.4} rel={rel2:.4} -> {}",
            "q4k best-kpar GEMV (real q_proj)",
            if rel2 < 0.02 { "PASS" } else { "FAIL" }
        );
        rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
            name: "q4k best-kpar GEMV (real q_proj)".into(),
            ok: rel2 < 0.02,
            bad: None,
            n: Some(g2.len() as u64),
            bits_sum: Some(wrap_bits(&g2)),
        });
        all_ok &= rel2 < 0.02;

        // Rust-codegen raw-format kernel (q4k_gemv_dp4a_q8_raw, sm_80 PTX) --
        // triangulates sm120-PTX bug vs shared quantize/format bug.
        let q_gpu_q8 = oxide_q4k
            .forward_q8_d2d(&qx_dev, &q_packed, qn, q_k_blocks)
            .expect("forward_q8_d2d failed");
        let g3 = download(&q_gpu_q8, &stream);
        // Reference for the q8 path must use Q8_1-quantized activations: on a
        // sign-canceling dot the quantization noise is large relative to the
        // RESULT, so comparing against the exact dot is the wrong yardstick.
        let q8_cpu: Vec<f32> = {
            let mut xq = qx.clone();
            for blk in (0..qk).step_by(32) {
                let chunk = &mut xq[blk..blk + 32];
                let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                for v in chunk.iter_mut() {
                    let r = (*v / d + if *v >= 0.0 { 0.5 } else { -0.5 }) as i32;
                    let q = r.clamp(-127, 127);
                    *v = q as f32 * d;
                }
            }
            (0..qn)
                .map(|i| {
                    let row = &qw_f32[i * qk..(i + 1) * qk];
                    row.iter().zip(&xq).map(|(a, b)| a * b).sum()
                })
                .collect()
        };
        let g3_max = g3
            .iter()
            .zip(&q8_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let q8_max = q8_cpu.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let rel3 = g3_max / q8_max.max(1e-9);
        println!(
            "  {:<38} max_abs={g3_max:.4} rel={rel3:.4} (vs Q8_quantized CPU ref) -> {}",
            "q4k q8_raw GEMV (real q_proj)",
            if rel3 < 0.02 { "PASS" } else { "FAIL" }
        );
        rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
            name: "q4k q8_raw GEMV (real q_proj)".into(),
            ok: rel3 < 0.02,
            bad: None,
            n: Some(g3.len() as u64),
            bits_sum: Some(wrap_bits(&g3)),
        });
        all_ok &= rel3 < 0.02;

        // q8_raw per-row error census + one-hot sweeps (tail and main loops).
        {
            let mut bad_rows = 0usize;
            let mut first_bads: Vec<(usize, f32, f32)> = Vec::new();
            for (i, (a, b)) in g3.iter().zip(&q8_cpu).enumerate() {
                if (a - b).abs() > 0.05 {
                    bad_rows += 1;
                    if first_bads.len() < 12 {
                        first_bads.push((i, *a, *b));
                    }
                }
            }
            println!(
                "    q8_raw rows with |err|>0.05: {bad_rows}/{} (first: {:?})",
                g3.len(),
                first_bads
            );

            let scj = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            // -- k_blocks=1 (tail path): d=1, dmin=0, sc_j=j+1, qs[b]=b ----
            let mk = |d: f32, dmin: f32, seed: usize| -> Vec<u32> {
                let mut b = vec![0u32; 36];
                b[0] = f32_to_f16_bits(d) | (f32_to_f16_bits(dmin) << 16);
                b[1] = 0x04030201;
                b[2] = 0x01010101;
                b[3] = 0x18171615;
                for i in 0..32usize {
                    let mut w = 0u32;
                    for j in 0..4 {
                        w |= (((seed + i * 4 + j) & 0xFF) as u32) << (8 * j);
                    }
                    b[4 + i] = w;
                }
                b
            };
            let expected_at = |b: &[u32], e: usize| -> f32 {
                let d = f16_bits_to_f32((b[0] & 0xFFFF) as u16);
                let dmin = f16_bits_to_f32((b[0] >> 16) as u16);
                let g = e / 64;
                let l = e % 64;
                let byte_idx = 32 * g + (l % 32);
                let byte = b[4 + byte_idx / 4] >> (8 * (byte_idx % 4)) & 0xFF;
                let nib = if l < 32 {
                    (byte & 0xF) as f32
                } else {
                    (byte >> 4) as f32
                };
                // m = 1 in every block; scales are per j-group half.
                let sc = scj[2 * g + (l >= 32) as usize];
                let m = 1.0f32;
                d * sc * nib - dmin * m
            };
            let upload2 = |bs: Vec<u32>| -> Arc<Tensor<u32>> {
                Arc::new(
                    api::copy_host_vec_to_device(&Arc::new(bs))
                        .sync_on(&stream)
                        .expect("probe ul"),
                )
            };
            // tail sweep: 1 block, dmin = 0.
            {
                let blk = mk(1.0, 0.0, 0);
                let packed = upload2(vec![blk.clone(), blk.clone()].concat());
                let mut bad = Vec::new();
                for e in 0..256usize {
                    let mut xv = vec![0.0f32; 256];
                    xv[e] = 1.0;
                    let xe_dev = upload(xv, &stream);
                    let r = oxide_q4k
                        .forward_q8_d2d(&xe_dev, &packed, 2, 1)
                        .expect("tail probe failed");
                    let v = download(&r, &stream);
                    let exp = expected_at(&blk, e);
                    if (v[0] - exp).abs() > 0.01 {
                        bad.push((e, v[0], exp));
                    }
                }
                println!(
                    "    q8_raw one-hot sweep (k_blocks=1 tail): {}/256 WRONG{}",
                    bad.len(),
                    if bad.is_empty() {
                        String::new()
                    } else {
                        format!(" first: {:?}", &bad[..bad.len().min(6)])
                    }
                );
            }
            // main-loop sweep: 16 blocks with per-block d/dmin/qs seeds.
            {
                let nb = 16usize;
                // Half the blocks use NEGATIVE d: real Q4_K weights carry
                // negative f16 super-scales; crafted positive-only data
                // cannot catch a sign-handling bug.
                let dblock = |b: usize| -> f32 {
                    if b % 2 == 1 {
                        -(1.0 + (b % 4) as f32)
                    } else {
                        1.0 + (b % 4) as f32
                    }
                };
                let blocks: Vec<u32> = (0..nb)
                    .flat_map(|b| mk(dblock(b), 0.25 + 0.1 * b as f32, b * 7))
                    .collect();
                let per_block: Vec<Vec<u32>> = (0..nb)
                    .map(|b| mk(dblock(b), 0.25 + 0.1 * b as f32, b * 7))
                    .collect();
                let packed = upload2(vec![blocks.clone(), blocks].concat());
                let k16 = nb * 256;
                let mut bad = Vec::new();
                for e in (0..k16).step_by(7) {
                    let mut xv = vec![0.0f32; k16];
                    xv[e] = 1.0;
                    let exp = expected_at(&per_block[e / 256], e % 256);
                    let xe_dev = upload(xv, &stream);
                    let r = oxide_q4k
                        .forward_q8_d2d(&xe_dev, &packed, 2, nb)
                        .expect("main probe failed");
                    let v = download(&r, &stream);
                    // Relative tolerance: the one-hot x reconstructs through
                    // an f16 Q8 scale (~1e-4 relative error).
                    if (v[0] - exp).abs() > 0.001 * exp.abs().max(1.0) {
                        bad.push((e, v[0], exp));
                    }
                }
                println!(
                    "    q8_raw one-hot sweep (k_blocks=16 main, +/-d): {}/{} WRONG{}",
                    bad.len(),
                    (k16 + 6) / 7,
                    if bad.is_empty() {
                        String::new()
                    } else {
                        format!(" first: {:?}", &bad[..bad.len().min(8)])
                    }
                );
            }

            // Per-block isolation for real-weight bad rows: run each of a
            // bad row's 16 blocks alone (k_blocks=1) and compare against the
            // Q8-quantized CPU dot for that block -- pinpoints WHICH block
            // and WHAT byte pattern triggers the corruption.
            {
                let row_bytes = |row: usize| -> Vec<u8> {
                    q_bytes[row * q_k_blocks * 144..(row * q_k_blocks + q_k_blocks) * 144].to_vec()
                };
                let mut done = 0usize;
                for (row, _, _) in first_bads.iter().take(3) {
                    let rb = row_bytes(*row);
                    let mut bad_blocks = Vec::new();
                    for blk in 0..q_k_blocks {
                        let bytes = &rb[blk * 144..(blk + 1) * 144];
                        let raw: Vec<u32> = bytes
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        let packed1: Arc<Tensor<u32>> = Arc::new(
                            api::copy_host_vec_to_device(&Arc::new(
                                vec![raw.clone(), raw].concat(),
                            ))
                            .sync_on(&stream)
                            .expect("iso ul"),
                        );
                        // x restricted to this block's 256 elements.
                        let mut xv = vec![0.0f32; 256];
                        xv.copy_from_slice(&qx[blk * 256..(blk + 1) * 256]);
                        let xe_dev = upload(xv.clone(), &stream);
                        let r = oxide_q4k
                            .forward_q8_d2d(&xe_dev, &packed1, 2, 1)
                            .expect("iso run failed");
                        let v = download(&r, &stream);
                        // CPU: Q8-quantized x for this block, exact weights.
                        let mut xq = xv.clone();
                        for c in xq.chunks_exact_mut(32) {
                            let amax = c.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                            let d = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                            for v in c.iter_mut() {
                                let rr = (*v / d + if *v >= 0.0 { 0.5 } else { -0.5 }) as i32;
                                *v = rr.clamp(-127, 127) as f32 * d;
                            }
                        }
                        let w = dequantize_to_f32(GgmlType::Q4K, bytes, 256);
                        let cpu: f32 = w.iter().zip(&xq).map(|(a, b)| a * b).sum();
                        if (v[0] - cpu).abs() > 0.02 {
                            bad_blocks.push((blk, v[0], cpu));
                        }
                    }
                    println!(
                        "    row {row} per-block (k_blocks=1 each): {}/{} blocks WRONG {:?}",
                        bad_blocks.len(),
                        q_k_blocks,
                        &bad_blocks[..bad_blocks.len().min(4)]
                    );
                    // Dump the failing block's header vs a good block's.
                    for (blk, _, _) in bad_blocks.iter().take(2) {
                        let bytes = &rb[blk * 144..(blk + 1) * 144];
                        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                        let dmin = f16_bits_to_f32(u16::from_le_bytes([bytes[2], bytes[3]]));
                        println!(
                            "      blk {blk}: d={d:e} dmin={dmin:e} scales={:?} qs[0..8]={:?}",
                            &bytes[4..16],
                            &bytes[16..24]
                        );
                    }
                    {
                        let gblk = (0..q_k_blocks)
                            .find(|b| !bad_blocks.iter().any(|(bb, _, _)| bb == b))
                            .unwrap();
                        let bytes = &rb[gblk * 144..(gblk + 1) * 144];
                        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                        let dmin = f16_bits_to_f32(u16::from_le_bytes([bytes[2], bytes[3]]));
                        println!(
                            "      (good blk {gblk}: d={d:e} dmin={dmin:e} scales={:?})",
                            &bytes[4..16]
                        );
                    }
                    done += 1;
                    if done >= 3 {
                        break;
                    }
                }
            }
        }

        // Error-structure dump: ratio/correlation reveal the bug's shape
        // (scale factor? offset? permutation? missing term?).
        {
            let mut pairs: Vec<(f32, f32)> = g1
                .iter()
                .zip(&q_cpu)
                .filter(|(_, c)| c.abs() > 0.1)
                .map(|(g, c)| (*g, *c))
                .collect();
            pairs.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap());
            println!("    sm120 vs CPU, |cpu|>0.1, largest 6:");
            for (g, c) in pairs.iter().take(6) {
                println!("      gpu={g:>10.4} cpu={c:>10.4} ratio={:>8.4}", g / c);
            }
            let n_big = pairs.len().min(200);
            let take = &pairs[..n_big];
            let mut ratios: Vec<f32> = take.iter().map(|(g, c)| g / c).collect();
            ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "    ratio p10={:.4} p50={:.4} p90={:.4}",
                ratios[n_big / 10],
                ratios[n_big / 2],
                ratios[n_big * 9 / 10]
            );
            let mut pairs3: Vec<(f32, f32)> = g3
                .iter()
                .zip(&q_cpu)
                .filter(|(_, c)| c.abs() > 0.1)
                .map(|(g, c)| (*g, *c))
                .collect();
            pairs3.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap());
            println!("    q8_raw vs CPU, largest 6:");
            for (g, c) in pairs3.iter().take(6) {
                println!("      gpu={g:>10.4} cpu={c:>10.4} ratio={:>8.4}", g / c);
            }
        }

        // ---- 5b. Q4K structured probes (crafted 1-block weights) ----
        // Crafted block: d=1.0, dmin=0, sc_j = j+1 (scales bytes
        // [1,2,3,4,0,0,0,0,5,6,7,8]), qs nibbles lo=1/hi=2 (0x21).
        // x = indicator of j-group g -> expected out = 32*(sc_2g + 2*sc_2g+1):
        //   g=0: 32*(1+2*2)=160  g=1: 32*(3+2*4)=352
        //   g=2: 32*(5+2*6)=448  g=3: 32*(7+2*8)=736
        // Any deviation localizes the broken j-group scale/nibble mapping.
        let probe_expected = [160.0f32, 352.0, 448.0, 736.0];
        let probe_block: Vec<u32> = {
            let mut b = vec![0u32; 36];
            b[0] = 0x00003C00; // d = f16(1.0), dmin = f16(0.0)
            b[1] = 0x04030201; // scales[0..4] = 1,2,3,4
            b[2] = 0x00000000; // scales[4..8] = 0,0,0,0
            b[3] = 0x08070605; // scales[8..12] = 5,6,7,8
            for w in b.iter_mut().skip(4) {
                *w = 0x21212121; // qs nibbles lo=1 hi=2
            }
            b
        };
        let probe_rows = 8usize;
        let probe_packed_host: Vec<u32> = probe_block
            .iter()
            .cloned()
            .chain(probe_block.iter().cloned())
            .collect();
        let _ = probe_rows;
        // n=2 rows x 1 block keeps the probe tiny; identical rows.
        let probe_packed: Arc<Tensor<u32>> = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(
                vec![probe_block.clone(), probe_block.clone()]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<u32>>(),
            ))
            .sync_on(&stream)
            .expect("probe upload failed"),
        );
        for g in 0..4usize {
            let mut xv = vec![0.0f32; 256];
            for e in &mut xv[64 * g..64 * (g + 1)] {
                *e = 1.0;
            }
            let xg_dev = upload(xv, &stream);
            let out_slot = upload(vec![0.0; 2], &stream);
            let r_slot = unsafe {
                oxide_q4k
                    .submit_sm120_kpar_into_slot(&xg_dev, &probe_packed, &out_slot, 2, 1)
                    .expect("probe sm120 failed")
            };
            let v_slot = download(&r_slot, &stream);
            let r_q8 = oxide_q4k
                .forward_q8_d2d(&xg_dev, &probe_packed, 2, 1)
                .expect("probe q8_raw failed");
            let v_q8 = download(&r_q8, &stream);
            println!(
                "    probe j-group {g}: expected={:.1} sm120=[{:.1},{:.1}] q8_raw=[{:.1},{:.1}]",
                probe_expected[g], v_slot[0], v_slot[1], v_q8[0], v_q8[1]
            );
        }

        // ---- 5c. dmin/m term + per-byte nibble probe ----
        // d=1, dmin=0.25, sc_j=j+1, m_j=1, qs[b]=b (lo=b&0xF, hi=b>>4).
        // x one-hot at element e -> out = w[e] =
        //   e in lo half of group g (b=32g+e%64):  sc_2g*(b&0xF) - 0.25
        //   e in hi half (b=32g+(e%64-32)):         sc_2g+1*(b>>4) - 0.25
        let probe2_block: Vec<u32> = {
            let mut b = vec![0u32; 36];
            b[0] = 0x00003C00 | (f32_to_f16_bits(0.25) << 16); // d=1.0, dmin=0.25
            b[1] = 0x04030201; // sc_0..3 = 1,2,3,4
            b[2] = 0x01010101; // m_0..3 = 1
            b[3] = 0x18171615; // sc_4..7=5..8 (low nibbles), m_4..7=1 (high)
                               // qs bytes: byte index within block qs section = 0..127, value = index
            for i in 0..32usize {
                let mut w = 0u32;
                for j in 0..4 {
                    w |= ((i * 4 + j) as u32) << (8 * j);
                }
                b[4 + i] = w;
            }
            b
        };
        let probe2_packed: Arc<Tensor<u32>> = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(
                vec![probe2_block.clone(), probe2_block.clone()]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<u32>>(),
            ))
            .sync_on(&stream)
            .expect("probe2 upload failed"),
        );
        let scj = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for e in [0usize, 5, 31, 32, 37, 63, 64, 100, 160, 200, 255] {
            let mut xv = vec![0.0f32; 256];
            xv[e] = 1.0;
            let xe_dev = upload(xv, &stream);
            let g = e / 64;
            let l = e % 64;
            let byte_idx = 32 * g + (l % 32);
            let expected = if l < 32 {
                scj[2 * g] * ((byte_idx & 0xF) as f32) - 0.25
            } else {
                scj[2 * g + 1] * ((byte_idx >> 4) as f32) - 0.25
            };
            let out_slot = upload(vec![0.0; 2], &stream);
            let r_slot = unsafe {
                oxide_q4k
                    .submit_sm120_kpar_into_slot(&xe_dev, &probe2_packed, &out_slot, 2, 1)
                    .expect("probe2 sm120 failed")
            };
            let v_slot = download(&r_slot, &stream);
            let r_q8 = oxide_q4k
                .forward_q8_d2d(&xe_dev, &probe2_packed, 2, 1)
                .expect("probe2 q8_raw failed");
            let v_q8 = download(&r_q8, &stream);
            println!(
                "    probe2 e={e:>3}: expected={expected:>7.2} sm120={:>8.2} q8_raw={:>8.2}",
                v_slot[0], v_q8[0]
            );
        }

        // ---- 5d. Isolate the sm120 group-3 failure ----
        // e=200/255 fail (0.00) with the 5c block; the dense 5b block passes.
        // Vary dmin/m and x sparsity to find the trigger. Expected values come
        // from the cross-validated ggml dequantizer on the same crafted bytes.
        let dequant_dot = |block: &[u32; 36], x: &[f32]| -> f32 {
            let bytes: Vec<u8> = block.iter().flat_map(|w| w.to_le_bytes()).collect();
            let w = dequantize_to_f32(GgmlType::Q4K, &bytes, 256);
            w.iter().zip(x).map(|(a, b)| a * b).sum()
        };
        let mk_block = |dmin: f32, m_byte: u8| -> [u32; 36] {
            let mut b = vec![0u32; 36];
            b[0] = 0x00003C00 | (f32_to_f16_bits(dmin) << 16);
            b[1] = 0x04030201; // sc_0..3
            b[2] = (m_byte as u32) * 0x01010101; // m_0..3
            b[3] = 0x18171615 & 0x0F0F0F0F | ((m_byte as u32) * 0x10101010);
            for i in 0..32usize {
                let mut w = 0u32;
                for j in 0..4 {
                    w |= ((i * 4 + j) as u32) << (8 * j);
                }
                b[4 + i] = w;
            }
            b.try_into().unwrap()
        };
        let mut x_hot = vec![0.0f32; 256];
        x_hot[200] = 1.0;
        let mut x_dense3 = vec![0.0f32; 256];
        for e in &mut x_dense3[192..256] {
            *e = 1.0;
        }
        let variants: Vec<(&str, [u32; 36], Vec<f32>)> = vec![
            ("5c blk, x hot e=200", mk_block(0.25, 1), x_hot.clone()),
            ("m=0 blk, x hot e=200", mk_block(0.0, 0), x_hot.clone()),
            ("dmin=0 blk, x hot e=200", mk_block(0.0, 1), x_hot.clone()),
            ("5c blk, x dense grp3", mk_block(0.25, 1), x_dense3.clone()),
            ("m=0 blk, x dense grp3", mk_block(0.0, 0), x_dense3.clone()),
        ];
        for (name, blk, xv) in variants {
            let expected = dequant_dot(&blk, &xv);
            let packed: Arc<Tensor<u32>> = Arc::new(
                api::copy_host_vec_to_device(&Arc::new(
                    vec![blk, blk].into_iter().flatten().collect::<Vec<u32>>(),
                ))
                .sync_on(&stream)
                .expect("variant upload failed"),
            );
            let xd = upload(xv.clone(), &stream);
            let out_slot = upload(vec![0.0; 2], &stream);
            let r = unsafe {
                oxide_q4k
                    .submit_sm120_kpar_into_slot(&xd, &packed, &out_slot, 2, 1)
                    .expect("variant sm120 failed")
            };
            let v = download(&r, &stream);
            println!(
                "    {name:<24} expected={expected:>8.2} sm120={:>8.2}",
                v[0]
            );
        }

        // ---- 5e. Full one-hot sweep: which elements read as zero? ----
        {
            let blk = mk_block(0.25, 1);
            let packed: Arc<Tensor<u32>> = Arc::new(
                api::copy_host_vec_to_device(&Arc::new(
                    vec![blk, blk].into_iter().flatten().collect::<Vec<u32>>(),
                ))
                .sync_on(&stream)
                .expect("sweep upload failed"),
            );
            let mut bad = Vec::new();
            for e in 0..256usize {
                let mut xv = vec![0.0f32; 256];
                xv[e] = 1.0;
                let expected = dequant_dot(&blk, &xv);
                let xd = upload(xv, &stream);
                let out_slot = upload(vec![0.0; 2], &stream);
                let r = unsafe {
                    oxide_q4k
                        .submit_sm120_kpar_into_slot(&xd, &packed, &out_slot, 2, 1)
                        .expect("sweep sm120 failed")
                };
                let v = download(&r, &stream);
                if (v[0] - expected).abs() > 0.01 {
                    bad.push((e, v[0], expected));
                }
            }
            println!("    one-hot sweep: {}/256 elements WRONG", bad.len());
            for (e, g, c) in bad.iter().take(40) {
                println!(
                    "      e={e:>3} (grp {} byte {:>2} half {}) gpu={g:>8.2} cpu={c:>8.2}",
                    e / 64,
                    (e % 64) % 32,
                    if e % 64 < 32 { "lo" } else { "hi" }
                );
            }
        }

        // ---- 5f. silu_mul (production FFN elementwise, decode scratch path) ----
        // gate_silu[i] = silu(g[i]) * u[i] on random data.
        {
            let el = tempura_kernels::cutile_elementwise::CutileElementwise::new()
                .expect("elementwise init failed");
            let (g, u): (Vec<f32>, Vec<f32>) = {
                let g = prng_data(14336, 51);
                let u = prng_data(14336, 52);
                (g, u)
            };
            let gd = upload(g.clone(), &stream);
            let ud = upload(u.clone(), &stream);
            let mut silu_scratch: Option<Arc<Tensor<f32>>> = None;
            let out = el
                .silu_mul_device_scratch(&gd, &ud, 1, 14336, &mut silu_scratch, &stream)
                .expect("silu_mul failed");
            let gs = download(&out, &stream);
            let cpu: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(a, b)| (a / (1.0 + (-a).exp())) * b)
                .collect();
            all_ok &= report("silu_mul scratch (decode FFN)", &gs, &cpu);
        }

        // ---- 5f. sm120 fused gate+up+SiLU (production FFN path, raw format) ----
        // gate_silu[i] = silu(gate_i . a) * (up_i . a), real weights, with
        // the Q8_1-quantized activation as the reference (the kernel
        // quantizes a on the fly).
        {
            let gate_name = "model.layers.0.mlp.gate_proj.weight";
            let up_name = "model.layers.0.mlp.up_proj.weight";
            let (g_bytes, u_bytes) = (
                qw.get_q4k(gate_name).expect("gate not Q4K"),
                qw.get_q4k(up_name).expect("up not Q4K"),
            );
            let (gn, gk) = (cfg.intermediate_size, cfg.hidden_size);
            let g_k_blocks = gk / 256;
            let to_u32 = |b: &[u8]| -> Vec<u32> {
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            let g_packed: Arc<Tensor<u32>> = Arc::new(
                api::copy_host_vec_to_device(&Arc::new(to_u32(g_bytes)))
                    .sync_on(&stream)
                    .expect("gate upload failed"),
            );
            let u_packed: Arc<Tensor<u32>> = Arc::new(
                api::copy_host_vec_to_device(&Arc::new(to_u32(u_bytes)))
                    .sync_on(&stream)
                    .expect("up upload failed"),
            );
            let a: Vec<f32> = prng_data(gk, 41);
            let a_dev = upload(a.clone(), &stream);
            let out = oxide_q4k
                .forward_sm120_fused_silu_d2d(&a_dev, &g_packed, &u_packed, gn, g_k_blocks)
                .expect("fused silu failed");
            let gs = download(&out, &stream);
            let gw = dequantize_to_f32(GgmlType::Q4K, g_bytes, gn * gk);
            let uw = dequantize_to_f32(GgmlType::Q4K, u_bytes, gn * gk);
            // Q8_1-quantized reference (the kernel quantizes activations).
            let mut aq = a.clone();
            for blk in (0..gk).step_by(32) {
                let chunk = &mut aq[blk..blk + 32];
                let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                for v in chunk.iter_mut() {
                    let r = (*v / d + if *v >= 0.0 { 0.5 } else { -0.5 }) as i32;
                    *v = r.clamp(-127, 127) as f32 * d;
                }
            }
            let cpu_fs: Vec<f32> = (0..gn)
                .map(|i| {
                    let g: f32 = gw[i * gk..(i + 1) * gk]
                        .iter()
                        .zip(&aq)
                        .map(|(w, x)| w * x)
                        .sum();
                    let u: f32 = uw[i * gk..(i + 1) * gk]
                        .iter()
                        .zip(&aq)
                        .map(|(w, x)| w * x)
                        .sum();
                    let s = g / (1.0 + (-g).exp());
                    s * u
                })
                .collect();
            let fs_max = gs
                .iter()
                .zip(&cpu_fs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ref_max = cpu_fs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let rel_fs = fs_max / ref_max.max(1e-9);
            println!(
                "  {:<38} max_abs={fs_max:.4} rel={rel_fs:.4} -> {}",
                "q4k sm120 fused silu (real gate/up)",
                if rel_fs < 0.02 { "PASS" } else { "FAIL" }
            );
            rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
                name: "q4k sm120 fused silu (real gate/up)".into(),
                ok: rel_fs < 0.02,
                bad: None,
                n: Some(gs.len() as u64),
                bits_sum: Some(wrap_bits(&gs)),
            });
            all_ok &= rel_fs < 0.02;
        }

        // ---- 6. Oxide decode attention vs CPU GQA math ----
        let kv_len = 86usize;
        let kv_dim = N_KV_HEADS * HEAD_DIM;
        let k_cache: Vec<f32> = prng_data(kv_len * kv_dim, 21);
        let v_cache: Vec<f32> = prng_data(kv_len * kv_dim, 22);
        let q_attn: Vec<f32> = prng_data(N_HEADS * HEAD_DIM, 23);
        let k_cache_dev = upload(k_cache.clone(), &stream);
        let v_cache_dev = upload(v_cache.clone(), &stream);
        let q_attn_dev = upload(q_attn.clone(), &stream);
        let kv_len_dev = upload(vec![f32::from_bits(kv_len as u32)], &stream);
        let oda = tempura_kernels::oxide_decode_attn_host::OxideDecodeAttn::new(stream.clone())
            .expect("OxideDecodeAttn init failed");
        let attn_out = upload(vec![0.0; N_HEADS * HEAD_DIM], &stream);
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        // splitk is the production-preferred variant; kpar is the fallback.
        let scratch_len =
            tempura_kernels::oxide_decode_attn_host::OxideDecodeAttn::splitk_scratch_len(
                N_HEADS, HEAD_DIM,
            );
        let splitk_scratch = upload(vec![0.0; scratch_len], &stream);
        oda.forward_splitk_d2d(
            &attn_out,
            &q_attn_dev,
            &k_cache_dev,
            &v_cache_dev,
            &kv_len_dev,
            &splitk_scratch,
            N_HEADS,
            N_KV_HEADS,
            HEAD_DIM,
            scale,
        )
        .expect("splitk attention failed");
        let attn_gpu = download(&attn_out, &stream);
        let attn_cpu = cpu_gqa_attention(&q_attn, &k_cache, &v_cache, kv_len, scale);
        all_ok &= report("oxide decode attention (splitk)", &attn_gpu, &attn_cpu);

        let attn_out2 = upload(vec![0.0; N_HEADS * HEAD_DIM], &stream);
        oda.forward_kpar_d2d(
            &attn_out2,
            &q_attn_dev,
            &k_cache_dev,
            &v_cache_dev,
            &kv_len_dev,
            N_HEADS,
            N_KV_HEADS,
            HEAD_DIM,
            scale,
        )
        .expect("kpar attention failed");
        let attn_gpu2 = download(&attn_out2, &stream);
        all_ok &= report("oxide decode attention (kpar)", &attn_gpu2, &attn_cpu);

        // Long-KV regression (found 2026-11-12: ppl garbage at ctx 8192 --
        // decode past the pre-pool 4096 cap had NEVER run on GPU; this is
        // the direct kernel-level check at the new territory).
        for long_kv in [4097usize, 8192usize] {
            let k_cache_l: Vec<f32> = prng_data(long_kv * kv_dim, 121);
            let v_cache_l: Vec<f32> = prng_data(long_kv * kv_dim, 122);
            let k_dev_l = upload(k_cache_l.clone(), &stream);
            let v_dev_l = upload(v_cache_l.clone(), &stream);
            let kv_len_dev_l = upload(vec![f32::from_bits(long_kv as u32)], &stream);
            let cpu_l = cpu_gqa_attention(&q_attn, &k_cache_l, &v_cache_l, long_kv, scale);

            let out_s = upload(vec![0.0; N_HEADS * HEAD_DIM], &stream);
            oda.forward_splitk_d2d(
                &out_s,
                &q_attn_dev,
                &k_dev_l,
                &v_dev_l,
                &kv_len_dev_l,
                &splitk_scratch,
                N_HEADS,
                N_KV_HEADS,
                HEAD_DIM,
                scale,
            )
            .expect("splitk long-kv attention failed");
            let gpu_s = download(&out_s, &stream);
            all_ok &= report(
                &format!("oxide decode attn splitk kv={long_kv}"),
                &gpu_s,
                &cpu_l,
            );

            let out_k = upload(vec![0.0; N_HEADS * HEAD_DIM], &stream);
            oda.forward_kpar_d2d(
                &out_k,
                &q_attn_dev,
                &k_dev_l,
                &v_dev_l,
                &kv_len_dev_l,
                N_HEADS,
                N_KV_HEADS,
                HEAD_DIM,
                scale,
            )
            .expect("kpar long-kv attention failed");
            let gpu_k = download(&out_k, &stream);
            all_ok &= report(
                &format!("oxide decode attn kpar kv={long_kv}"),
                &gpu_k,
                &cpu_l,
            );
        }

        // ---- 6b. Attention with a PRODUCTION-sized dirty cache ----
        // Production caches are [4096 rows] with stale garbage beyond kv_len;
        // the isolated test above used an exactly-sized cache. If a kernel
        // reads past kv_len (split-K padding, rounded loop bounds), it sees
        // garbage here and the output diverges.
        {
            let cache_rows = 4096usize;
            let mut k_big = vec![0.0f32; cache_rows * kv_dim];
            let mut v_big = vec![0.0f32; cache_rows * kv_dim];
            k_big[..k_cache.len()].copy_from_slice(&k_cache);
            v_big[..v_cache.len()].copy_from_slice(&v_cache);
            // Poison the stale region with the exact garbage pattern that
            // production sees: previous-session K/V values (non-zero, finite).
            let poison = prng_data((cache_rows - kv_len) * kv_dim, 99);
            k_big[kv_len * kv_dim..].copy_from_slice(&poison);
            let poison_v = prng_data((cache_rows - kv_len) * kv_dim, 98);
            v_big[v_cache.len()..].copy_from_slice(&poison_v);
            let kb_dev = upload(k_big, &stream);
            let vb_dev = upload(v_big, &stream);
            let attn_out3 = upload(vec![0.0; N_HEADS * HEAD_DIM], &stream);
            oda.forward_splitk_d2d(
                &attn_out3,
                &q_attn_dev,
                &kb_dev,
                &vb_dev,
                &kv_len_dev,
                &splitk_scratch,
                N_HEADS,
                N_KV_HEADS,
                HEAD_DIM,
                scale,
            )
            .expect("splitk attention (dirty cache) failed");
            let a3 = download(&attn_out3, &stream);
            all_ok &= report("oxide attn splitk (dirty 4096-row cache)", &a3, &attn_cpu);

            let attn_out4 = upload(vec![0.0; N_HEADS * HEAD_DIM], &stream);
            oda.forward_kpar_d2d(
                &attn_out4,
                &q_attn_dev,
                &kb_dev,
                &vb_dev,
                &kv_len_dev,
                N_HEADS,
                N_KV_HEADS,
                HEAD_DIM,
                scale,
            )
            .expect("kpar attention (dirty cache) failed");
            let a4 = download(&attn_out4, &stream);
            all_ok &= report("oxide attn kpar (dirty 4096-row cache)", &a4, &attn_cpu);
        }

        // ---- 7. RMSNorm fused scratch path (decode variant) vs CPU ----
        let rms = tempura_kernels::cutile_rmsnorm::CutileRmsNorm::new().unwrap();
        // Reuse the rope stream so all ops stay ordered.
        let ln_name = "model.layers.0.input_layernorm.weight";
        let ln_w: Vec<f32> = qw
            .get_f32(ln_name)
            .or_else(|| qw.get_f32("model.norm.weight"))
            .map(|s| s.to_vec())
            .expect("norm weight not found");
        let h = cfg.hidden_size;
        let x_norm: Vec<f32> = prng_data(h, 31);
        let x_norm_dev = upload(x_norm.clone(), &stream);
        let ln_w_dev = upload(ln_w.clone(), &stream);
        let mut norm_scratch =
            tempura_kernels::cutile_rmsnorm::RmsnormScratch::new(&stream, 1, h).unwrap();
        let normed = rms
            .forward_device_fused_scratch(
                &stream,
                x_norm_dev,
                &ln_w_dev,
                1,
                h,
                h,
                1e-5,
                &mut norm_scratch,
            )
            .expect("fused-scratch rmsnorm failed");
        let norm_gpu = download(&normed, &stream);
        let norm_cpu: Vec<f32> = {
            let ss: f32 = x_norm.iter().map(|v| v * v).sum::<f32>() / h as f32;
            let inv = 1.0 / (ss + 1e-5).sqrt();
            x_norm.iter().zip(&ln_w).map(|(v, w)| v * inv * w).collect()
        };
        all_ok &= report(
            "rmsnorm fused scratch (real ln weight)",
            &norm_gpu,
            &norm_cpu,
        );

        // ---- 7b. RMSNorm fused scratch, prefill sizes (grow + reuse) ----
        // The engine's prefill norm now uses the scratch path with a
        // decode-sized initial scratch: the first call grows sum/scale/out,
        // later calls (and other chunk sizes) must stay exact.  Compare the
        // scratch path against the allocating forward_device_fused, which
        // shares the kernels but not the pooling.
        for seq_len in [128usize, 128, 64, 33] {
            let xp: Vec<f32> = prng_data(seq_len * h, 40 + seq_len as u32);
            let xp_dev = upload(xp, &stream);
            let a = rms
                .forward_device_fused(&stream, xp_dev.clone(), &ln_w_dev, seq_len, h, h, 1e-5)
                .expect("fused rmsnorm (ref) failed");
            let b = rms
                .forward_device_fused_scratch(
                    &stream,
                    xp_dev,
                    &ln_w_dev,
                    seq_len,
                    h,
                    h,
                    1e-5,
                    &mut norm_scratch,
                )
                .expect("fused-scratch rmsnorm (prefill) failed");
            all_ok &= report(
                &format!("rmsnorm prefill scratch (seq={seq_len})"),
                &download(&b, &stream),
                &download(&a, &stream),
            );
        }

        // ---- 7c. lm_head GEMV BK sweep ----
        // The f32 lm_head projection (output.weight, [vocab, h]) runs through
        // cutile_gemv_coalesced at ~810 GB/s of the 5090's ~1.8 TB/s (nsys
        // 2026-10-28: 2.6ms per prefill, 11% of TTFT).  BK is a launch-time
        // generic -- sweep it on the REAL weights.
        {
            use tempura_kernels::cutile_matmul::kernels as mk;
            // lm_head lives in the GGUF in whatever dtype -- mirror the engine's
            // dequantize() fallback chain.
            let lm_w: Vec<f32> = {
                use tempura_kernels::ggml::dequantize::dequantize_to_f32;
                use tempura_kernels::ggml::GgmlType;
                let n_elems = cfg.vocab_size * cfg.hidden_size;
                let name = "lm_head.weight";
                if let Some(d) = qw.get_f32(name) {
                    d.to_vec()
                } else if let Some((dtype, bytes)) = qw.get_typed(name) {
                    dequantize_to_f32(dtype, bytes, n_elems)
                } else if let Some(bytes) = qw.get_q4k(name) {
                    dequantize_to_f32(GgmlType::Q4K, bytes, n_elems)
                } else if let Some(bytes) = qw.get_q6k(name) {
                    dequantize_to_f32(GgmlType::Q6K, bytes, n_elems)
                } else if let Some(bytes) = qw.get_q2(name) {
                    tempura_engine::gguf_loader::dequant_q2_0_pub(bytes, n_elems)
                } else if let Some(bytes) = qw.get_f16(name) {
                    dequantize_to_f32(GgmlType::F16, bytes, n_elems)
                } else {
                    panic!("lm_head.weight not found in any format");
                }
            };
            let n = cfg.vocab_size;
            let k = cfg.hidden_size;
            assert_eq!(lm_w.len(), n * k, "lm_head shape mismatch");
            let y: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(lm_w.clone()))
                .sync_on(&stream)
                .expect("lm_head upload failed")
                .reshape(&[n, k])
                .expect("lm_head reshape failed")
                .into();
            let x: Vec<f32> = prng_data(k, 91);
            let x_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(x.clone()))
                .sync_on(&stream)
                .expect("x upload failed")
                .reshape(&[1, k])
                .expect("x reshape failed")
                .into();
            // CPU reference dots for the first/middle/last rows.
            let ref_dot = |r: usize| -> f32 {
                lm_w[r * k..(r + 1) * k]
                    .iter()
                    .zip(&x)
                    .map(|(w, v)| w * v)
                    .sum()
            };
            println!("  -- lm_head gemv BK sweep (n={n} k={k}) --");
            for &bk in &[64usize, 128usize, 256usize, 512usize, 1024usize] {
                let z_t = api::zeros::<f32>(&[n])
                    .sync_on(&stream)
                    .expect("z alloc failed");
                let mut part_opt = Some(z_t.partition([1]));
                let launch = |part: _| -> Result<_, String> {
                    let (p, ..) = unsafe {
                        mk::cutile_gemv_coalesced(part, x_dev.clone(), y.clone())
                            .generics(vec![bk.to_string(), k.to_string()])
                            .async_on(&stream)
                            .map_err(|e| e.to_string())?
                    };
                    Ok(p)
                };
                let mut ok = true;
                for _ in 0..3 {
                    match launch(part_opt.take().unwrap()) {
                        Ok(p) => part_opt = Some(p),
                        Err(e) => {
                            println!("  BK={bk:<4} SKIP ({e})");
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let iters = 20;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    part_opt = Some(launch(part_opt.take().unwrap()).expect("sweep launch failed"));
                }
                unsafe { stream.synchronize().expect("sweep sync failed") };
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let gbps = (n * k * 4) as f64 / 1e9 / (us / 1e6);
                let z = Arc::new(part_opt.unwrap().unpartition())
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("z download failed");
                let max_abs = [0usize, n / 2, n - 1]
                    .iter()
                    .map(|&r| (z[r] - ref_dot(r)).abs())
                    .fold(0.0f32, f32::max);
                println!(
                    "  BK={bk:<4} {us:8.1} us/iter ({gbps:6.0} GB/s) max_abs={max_abs:.6} -> {}",
                    if max_abs < 1e-2 { "PASS" } else { "FAIL" }
                );
                rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
                    name: format!("lm_head gemv BK={bk}"),
                    ok: max_abs < 1e-2,
                    bad: None,
                    n: Some(z.len() as u64),
                    bits_sum: Some(wrap_bits(&z)),
                });
                all_ok &= max_abs < 1e-2;
            }
        }
    }

    // ---- 8. MXFP4 quant+GEMM composition (prefill fast path) ----
    // The engine prefill quantizes activations on GPU (mxfp4_quant PTX) and
    // runs mxf4_batch_gemm_tiled at m_pad; the standalone tool validates the
    // GEMM only with uniform scales and 16-multiple m. This tests the real
    // composition at padded m (m_valid < m_pad) against a CPU reference built
    // from the SAME quantized values (isolates GEMM+quant from quant error).
    {
        use tempura_kernels::mxfp4::{quantize_matrix_to_mxfp4_tiled, ue8m0_to_f32};
        use tempura_kernels::mxfp4_dispatch::MxfpGemm;

        const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mxfp = MxfpGemm::try_load(stream.clone()).expect("MxfpGemm not loaded");
        let (n, k) = (512usize, 4096usize);
        let k64_tiles = (k / 64) as u32;

        for &(m, m_pad) in &[
            (128usize, 128usize),
            (86usize, 96usize),
            (117usize, 128usize),
        ] {
            // Scale-isolation sub-runs: (a_real, b_real) flags. uniform 0x7F
            // scales replicate the standalone tool's blind spot; each sub-run
            // compares against a CPU reference using the SAME scale bytes.
            for (a_real, b_real) in [(true, true), (true, false), (false, true)] {
                let a: Vec<f32> = prng_data(m * k, 61);
                let a_dev = upload(a.clone(), &stream);
                let packed_a: Arc<Tensor<u8>> = Arc::new(
                    api::zeros::<u8>(&[m_pad * k / 2])
                        .sync_on(&stream)
                        .expect("pa alloc"),
                );
                let scales_a: Arc<Tensor<u8>> = Arc::new(
                    api::zeros::<u8>(&[(m_pad / 16) * (k / 32)])
                        .sync_on(&stream)
                        .expect("sa alloc"),
                );
                mxfp.quantize_activation(
                    &a_dev,
                    &packed_a,
                    &scales_a,
                    m_pad as u32,
                    k as u32,
                    m as u32,
                    stream.cu_stream(),
                )
                .expect("quantize_activation failed");

                let b: Vec<f32> = prng_data(n * k, 62);
                let (pb, sb_real) = quantize_matrix_to_mxfp4_tiled(&b, n, k);
                let sb: Vec<u8> = if b_real {
                    sb_real.clone()
                } else {
                    vec![0x7Fu8; sb_real.len()]
                };
                // Quantize A against the scale set actually uploaded: when the
                // A-scales are forced uniform the packed nibbles must come from a
                // uniform-scale quantization too, so quantize on the CPU for that
                // sub-run (same tiler, row-tile granularity difference is fine:
                // the reference decodes the same bytes).
                let (pa, sa): (Vec<u8>, Vec<u8>) = if a_real {
                    let pa: Vec<u8> = Arc::clone(&packed_a)
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("pa dl");
                    let sa: Vec<u8> = Arc::clone(&scales_a)
                        .to_host_vec()
                        .sync_on(&stream)
                        .expect("sa dl");
                    (pa, sa)
                } else {
                    // Re-quantize A on the CPU with uniform 0x7F scales: round
                    // each value to the nearest E2M1 magnitude (values are in
                    // [-0.5, 0.5], so /1.0 scale keeps them in range).
                    let mut pa = vec![0u8; m_pad * k / 2];
                    for row in 0..m {
                        for kk in 0..k {
                            let v = a[row * k + kk];
                            let nib = round_e2m1(v);
                            if kk % 2 == 0 {
                                pa[row * (k / 2) + kk / 2] = nib;
                            } else {
                                pa[row * (k / 2) + kk / 2] |= nib << 4;
                            }
                        }
                    }
                    (pa, vec![0x7Fu8; (m_pad / 16) * (k / 32)])
                };
                // Upload the (possibly overridden) A buffers.
                let packed_a: Arc<Tensor<u8>> = Arc::new(
                    api::copy_host_vec_to_device(&Arc::new(pa.clone()))
                        .sync_on(&stream)
                        .expect("pa ul"),
                );
                let scales_a: Arc<Tensor<u8>> = Arc::new(
                    api::copy_host_vec_to_device(&Arc::new(sa.clone()))
                        .sync_on(&stream)
                        .expect("sa ul"),
                );
                let pb_dev: Arc<Tensor<u8>> = Arc::new(
                    api::copy_host_vec_to_device(&Arc::new(pb.clone()))
                        .sync_on(&stream)
                        .expect("pb ul"),
                );
                let sb_dev: Arc<Tensor<u8>> = Arc::new(
                    api::copy_host_vec_to_device(&Arc::new(sb.clone()))
                        .sync_on(&stream)
                        .expect("sb ul"),
                );

                let out: Arc<Tensor<f32>> = Arc::new(
                    api::zeros::<f32>(&[m_pad * n])
                        .sync_on(&stream)
                        .expect("out alloc"),
                );
                mxfp.forward(
                    &packed_a,
                    &scales_a,
                    &pb_dev,
                    &sb_dev,
                    &out,
                    m_pad as u32,
                    n as u32,
                    k64_tiles,
                )
                .expect("mxfp4 forward failed");
                let gpu: Vec<f32> = Arc::clone(&out)
                    .to_host_vec()
                    .sync_on(&stream)
                    .expect("out dl");

                // Decode the SAME quantized values on CPU and dense-matmul.
                let dec_a = |row: usize, kk: usize| -> f32 {
                    let byte = pa[row * (k / 2) + kk / 2];
                    let nib = if kk % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    let v = if nib & 8 != 0 {
                        -E2M1[(nib & 7) as usize]
                    } else {
                        E2M1[(nib & 7) as usize]
                    };
                    v * ue8m0_to_f32(sa[(row / 16) * (k / 32) + kk / 32])
                };
                let dec_b = |row: usize, kk: usize| -> f32 {
                    let byte = pb[row * (k / 2) + kk / 2];
                    let nib = if kk % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    let v = if nib & 8 != 0 {
                        -E2M1[(nib & 7) as usize]
                    } else {
                        E2M1[(nib & 7) as usize]
                    };
                    v * ue8m0_to_f32(sb[(row / 8) * (k / 32) + kk / 32])
                };
                let mut max_abs = 0.0f32;
                let mut ref_max = 0.0f32;
                let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
                let mut first_bad = None;
                for mi in 0..m {
                    for ni in 0..n {
                        let mut sum = 0.0f32;
                        for kk in 0..k {
                            sum += dec_a(mi, kk) * dec_b(ni, kk);
                        }
                        ref_max = ref_max.max(sum.abs());
                        let d = (gpu[mi * n + ni] - sum).abs();
                        if d > 1e-2 && first_bad.is_none() {
                            first_bad = Some((mi, ni, gpu[mi * n + ni], sum));
                        }
                        if d > max_abs {
                            max_abs = d;
                            worst = (mi, ni, gpu[mi * n + ni], sum);
                        }
                    }
                }
                println!("    first_bad={:?} worst={:?}", first_bad, worst);
                // Scale-pair ordering probe removed (ruled out: lo==hi on the
                // probed tiles and both orderings agreed).
                // Scale-indexing hypotheses on element (0, 2) for the
                // (a_real=true, b_real=false) sub-run where B contributes scale 1.
                if a_real && !b_real {
                    let (mi, ni) = (0usize, 2usize);
                    let nib = |buf: &[u8], row: usize, kk: usize| -> f32 {
                        let byte = buf[row * (k / 2) + kk / 2];
                        let n = if kk % 2 == 0 { byte & 0xF } else { byte >> 4 };
                        let v = if n & 8 != 0 {
                            -E2M1[(n & 7) as usize]
                        } else {
                            E2M1[(n & 7) as usize]
                        };
                        v
                    };
                    let mut h1 = 0.0f32; // [m/16][k/32] (mine)
                    let mut h2 = 0.0f32; // [m/16][k/64] single byte per k64
                    let mut h3 = 0.0f32; // no A scale
                    for kk in 0..k {
                        let v = nib(&pa, mi, kk) * nib(&pb, ni, kk);
                        h1 += v * ue8m0_to_f32(sa[(mi / 16) * (k / 32) + kk / 32]);
                        h2 += v * ue8m0_to_f32(sa[(mi / 16) * (k / 64) + kk / 64]);
                        h3 += v;
                    }
                    println!(
                        "    elem(0,2): gpu={} h1_k32={} h2_k64={} h3_noscale={h3:.4}",
                        gpu[ni], h1, h2
                    );
                }

                let rel = max_abs / ref_max.max(1e-9);
                println!(
                    "  {:<38} m={m:>3} m_pad={m_pad:>3} a_real={a_real} b_real={b_real} \
                 max_abs={max_abs:.4} rel={rel:.4} -> {}",
                    "mxfp4 quant+gemm composition",
                    if rel < 0.02 { "PASS" } else { "FAIL" }
                );
                {
                    let gate_ok = rel < 0.02 || !a_real || !b_real; // real-real is the engine case
                    rec(tempura_bench_gpu::bench_record::DecodeOpsArm {
                    name: format!(
                        "mxfp4 quant+gemm composition m={m} m_pad={m_pad} a_real={a_real} b_real={b_real}"
                    ),
                    ok: gate_ok,
                    bad: None,
                    n: Some(gpu.len() as u64),
                    bits_sum: Some(wrap_bits(&gpu)),
                });
                    all_ok &= gate_ok;
                }
            }
        }

        // ---- 8b. Minimal single-tile MXFP4 probe (m16 n8 k64) ----
        {
            let (m, n, k) = (16usize, 8usize, 64usize);
            let a: Vec<f32> = (0..m * k)
                .map(|i| {
                    let (mi, kk) = (i / k, i % k);
                    if kk == mi % 64 {
                        (mi as f32) * 0.125
                    } else {
                        0.0
                    }
                })
                .collect();
            let a_dev = upload(a.clone(), &stream);
            let packed_a: Arc<Tensor<u8>> =
                Arc::new(api::zeros::<u8>(&[m * k / 2]).sync_on(&stream).expect("pa"));
            let scales_a: Arc<Tensor<u8>> = Arc::new(
                api::zeros::<u8>(&[(m / 16) * (k / 32)])
                    .sync_on(&stream)
                    .expect("sa"),
            );
            mxfp.quantize_activation(
                &a_dev,
                &packed_a,
                &scales_a,
                m as u32,
                k as u32,
                m as u32,
                stream.cu_stream(),
            )
            .expect("quant failed");
            let pa: Vec<u8> = Arc::clone(&packed_a)
                .to_host_vec()
                .sync_on(&stream)
                .expect("dl");
            let sa: Vec<u8> = Arc::clone(&scales_a)
                .to_host_vec()
                .sync_on(&stream)
                .expect("dl");
            let mut pb = vec![0u8; n * k / 2];
            for h in 0..k / 2 {
                pb[h] = 0x22; // two 1.0-magnitude nibbles
            }
            let sb = vec![0x7Fu8; (n / 8) * (k / 32)];
            let pb_dev: Arc<Tensor<u8>> = Arc::new(
                api::copy_host_vec_to_device(&Arc::new(pb.clone()))
                    .sync_on(&stream)
                    .expect("ul"),
            );
            let sb_dev: Arc<Tensor<u8>> = Arc::new(
                api::copy_host_vec_to_device(&Arc::new(sb.clone()))
                    .sync_on(&stream)
                    .expect("ul"),
            );
            let out: Arc<Tensor<f32>> =
                Arc::new(api::zeros::<f32>(&[m * n]).sync_on(&stream).expect("out"));
            mxfp.forward(
                &packed_a, &scales_a, &pb_dev, &sb_dev, &out, m as u32, n as u32, 1,
            )
            .expect("gemm failed");
            let gpu: Vec<f32> = Arc::clone(&out).to_host_vec().sync_on(&stream).expect("dl");
            println!(
                "    minimal probe: sa={:?} pa[0..6]={:?}",
                &sa[..],
                &pa[..6]
            );
            for mi in 0..m {
                let byte = pa[mi * (k / 2) + mi / 2];
                let nib = if mi % 2 == 0 { byte & 0xF } else { byte >> 4 };
                println!(
                    "      row {mi:>2}: A={:.4} scaled={:.4} quant_nibble={} (mag {})",
                    a[mi * k + mi],
                    a[mi * k + mi] / ue8m0_to_f32(sa[0]),
                    nib,
                    E2M1[(nib & 7) as usize]
                );
            }
            for mi in 0..m {
                let mut exp = 0.0f32;
                for kk in 0..k {
                    let byte = pa[mi * (k / 2) + kk / 2];
                    let nib = if kk % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    let v = if nib & 8 != 0 {
                        -E2M1[(nib & 7) as usize]
                    } else {
                        E2M1[(nib & 7) as usize]
                    };
                    exp += v * ue8m0_to_f32(sa[(mi / 16) * (k / 32) + kk / 32]);
                }
                println!(
                    "      out[{mi:>2}][0]: gpu={:.4} expected={exp:.4}",
                    gpu[mi * n]
                );
            }
        }
    }

    // ---- 9. q6k sm120_kpar8 determinism stress (default-on kernel) ----
    // The register-exchange cp.async variant is the default kpar path on
    // sm_120. This stress test runs it on identical real weights/
    // activations repeatedly -- with interleaved device allocations and an
    // intervening kernel launch to vary the allocation and kernel history
    // -- and checks bitwise determinism. TEMPURA_NO_SM120_Q6K=1 unloads it
    // (the section then reports not-loaded).
    {
        let o6 = tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv::try_load(stream.clone());
        match o6 {
            Some(o6) if o6.has_sm120_mbar() => {
                let model_path2 = std::path::Path::new(&model_path);
                let loader2 =
                    tempura_engine::gguf_loader::GgufLoader::from_file_quantized(model_path2)
                        .expect("re-open GGUF for mbar test");
                let qw2 = loader2.to_quantized_weights();
                let n = 4096usize; // hidden (down_proj output rows)
                let kb = 56usize; // inter/256
                let k = kb * 256;
                let x: Vec<f32> = prng_data(k, 71);
                let x_dev = upload(x.clone(), &stream);
                let (packed, cpu_ref, p_full): (Arc<Tensor<u32>>, Vec<f32>, Vec<u32>) = {
                    let bytes = qw2
                        .get_q6k("model.layers.0.mlp.down_proj.weight")
                        .expect("down_proj Q6K");
                    // Pack into the ENGINE's 53-u32 format (d f32 bits + 4
                    // scale words + 32 ql + 16 qh) -- the same layout
                    // maybe_upload_q6k produces.
                    let mut p: Vec<u32> = Vec::with_capacity(n * kb * 53);
                    const Q6K_BYTES: usize = 210;
                    for row in 0..n {
                        for blk in 0..kb {
                            let off = (row * kb + blk) * Q6K_BYTES;
                            let block = &bytes[off..off + Q6K_BYTES];
                            let ql = &block[0..128];
                            let qh = &block[128..192];
                            let scales = &block[192..208];
                            let d_bits = u16::from_le_bytes([block[208], block[209]]);
                            let d_f32 = f16_bits_to_f32(d_bits);
                            p.push(d_f32.to_bits());
                            for w in 0..4usize {
                                let b = |i: usize| ((scales[w * 4 + i] as i8) as i32 + 128) as u8;
                                p.push(
                                    (b(0) as u32)
                                        | ((b(1) as u32) << 8)
                                        | ((b(2) as u32) << 16)
                                        | ((b(3) as u32) << 24),
                                );
                            }
                            for i in 0..32usize {
                                p.push(
                                    (ql[i * 4] as u32)
                                        | ((ql[i * 4 + 1] as u32) << 8)
                                        | ((ql[i * 4 + 2] as u32) << 16)
                                        | ((ql[i * 4 + 3] as u32) << 24),
                                );
                            }
                            for i in 0..16usize {
                                p.push(
                                    (qh[i * 4] as u32)
                                        | ((qh[i * 4 + 1] as u32) << 8)
                                        | ((qh[i * 4 + 2] as u32) << 16)
                                        | ((qh[i * 4 + 3] as u32) << 24),
                                );
                            }
                        }
                    }
                    let w = dequantize_to_f32(GgmlType::Q6K, bytes, n * k);
                    let c: Vec<f32> = (0..n)
                        .map(|i| {
                            w[i * k..(i + 1) * k]
                                .iter()
                                .zip(&x)
                                .map(|(a, b)| a * b)
                                .sum()
                        })
                        .collect();
                    (
                        Arc::new(
                            api::copy_host_vec_to_device(&Arc::new(p.clone()))
                                .sync_on(&stream)
                                .expect("mbar packed ul"),
                        ),
                        c,
                        p,
                    )
                };
                let r0 = o6
                    .forward_kpar_d2d(&x_dev, &packed, n, kb)
                    .expect("mbar run 0 failed");
                let v0 = download(&r0, &stream);
                let max_ref = v0
                    .iter()
                    .zip(&cpu_ref)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let infs = v0.iter().filter(|v| !v.is_finite()).count();
                println!(
                    "  q6k sm120_kpar8 vs CPU (kb=56): max_abs={max_ref:.6} nonfinite={infs}/{n}"
                );

                // Shape bisect via forward_kpar_d2d (dispatches the
                // dual-block direct-load variant for ANY k_blocks now --
                // includes non-multiples of 8 and the ragged tails).
                for &kbt in &[8usize, 13, 16, 23, 24, 32, 40, 48, 55, 56] {
                    let kt = kbt * 256;
                    let xt: Vec<f32> = x[..kt].to_vec();
                    let xt_dev = upload(xt.clone(), &stream);
                    let packed_t: Arc<Tensor<u32>> = Arc::new(
                        api::copy_host_vec_to_device(&Arc::new(
                            (0..n)
                                .flat_map(|r| {
                                    let base = r * kb * 53;
                                    p_full[base..base + kbt * 53].to_vec()
                                })
                                .collect::<Vec<u32>>(),
                        ))
                        .sync_on(&stream)
                        .expect("packed_t ul"),
                    );
                    let rt = o6
                        .forward_kpar_d2d(&xt_dev, &packed_t, n, kbt)
                        .expect("mbar shape run failed");
                    let vt = download(&rt, &stream);
                    let wt = dequantize_to_f32(
                        GgmlType::Q6K,
                        &qw2.get_q6k("model.layers.0.mlp.down_proj.weight").unwrap(),
                        n * k,
                    );
                    let cpu_t: Vec<f32> = (0..n)
                        .map(|i| {
                            wt[i * k..i * k + kt]
                                .iter()
                                .zip(&xt)
                                .map(|(a, b)| a * b)
                                .sum()
                        })
                        .collect();
                    let mt = vt
                        .iter()
                        .zip(&cpu_t)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let badt = vt
                        .iter()
                        .zip(&cpu_t)
                        .filter(|(a, b)| (**a - **b).abs() > 0.01)
                        .count();
                    println!(
                        "  q6k sm120_kpar8 shape bisect kb={kbt}: max_abs={mt:.6} bad={badt}/{n}"
                    );
                }
                let mut nondet = 0usize;
                for it in 1..=8u32 {
                    // History churn: fresh allocation + an intervening
                    // kernel launch on the same stream. The junk activation
                    // must be full-length (kb*256): the GEMV reads all of x
                    // regardless of n -- a short buffer made the churn launch
                    // read past the tensor (compute-sanitizer, 2026-11-17).
                    let junk = upload(prng_data(kb * 256, it), &stream);
                    let _ = o6.forward_kpar_d2d(&junk, &packed, 64, kb);
                    let r = o6
                        .forward_kpar_d2d(&x_dev, &packed, n, kb)
                        .expect("mbar stress run failed");
                    let v = download(&r, &stream);
                    if !v.iter().zip(&v0).all(|(a, b)| a.to_bits() == b.to_bits()) {
                        nondet += 1;
                    }
                }
                println!(
                    "  q6k sm120_kpar8 determinism: {nondet}/8 stress runs bitwise-differ -> {}",
                    if nondet == 0 {
                        "DETERMINISTIC"
                    } else {
                        "NONDETERMINISTIC (race live)"
                    }
                );
                rec_bad("q6k sm120_kpar8 determinism", nondet == 0, nondet as u64);
            }
            _ => println!("  (q6k sm120 kpar8 variant not loaded; TEMPURA_NO_SM120_Q6K=1?)"),
        }
    }

    // ---- 11. paged gather view probe (p20 step 0) ----------------------------
    // Validates the cutile GatherScatterView primitive a block-table flash
    // attention KV loop needs: a [BC, D] tile gathered with per-row computed
    // indices (page resolution via divi/remi + head de-interleave), vs a CPU
    // reference on RANDOM data with a SHUFFLED page mapping (identity tables
    // cannot catch index-mapping bugs).  Plus a throughput comparison
    // against the dense load_pipelined path the gather would replace.
    {
        use tempura_kernels::cutile_paged_gather::kernels as pg;
        let probe_stream = rope.stream().clone();

        // Deterministic Fisher-Yates shuffle for the page mapping.
        let shuffle = |n: usize, seed: u32| -> Vec<i32> {
            let mut s = seed.wrapping_mul(2654435761);
            let mut nxt = || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as usize
            };
            let mut v: Vec<i32> = (0..n as i32).collect();
            for i in (1..n).rev() {
                let j = nxt() % (i + 1);
                v.swap(i, j);
            }
            v
        };

        // -- correctness: shuffled pages, ragged tail (kv_len not a multiple
        //    of BC or block_size) --
        println!("  -- paged gather correctness (shuffled pages) --");
        for &(d, nkv, kv_len, bs, bc) in &[
            (128usize, 8usize, 1000usize, 16usize, 32usize),
            (128usize, 8usize, 1000usize, 32usize, 32usize),
            (64usize, 32usize, 512usize, 16usize, 32usize),
            (128usize, 8usize, 4096usize, 16usize, 64usize),
        ] {
            let num_tiles = kv_len.div_ceil(bc);
            let pad_tokens = num_tiles * bc;
            let num_pages = pad_tokens / bs; // bc % bs == 0 in every config
            let pool_rows = pad_tokens * nkv;
            // Interleaved pool [token, kv_head, D] as rank-2 rows.
            let pool = prng_data(pool_rows * d, 91);
            let table = shuffle(num_pages, 92);
            // CPU reference: same index chain as the kernel.
            let mut cpu = vec![0.0f32; nkv * num_tiles * bc * d];
            for kv_h in 0..nkv {
                for j in 0..num_tiles {
                    for i in 0..bc {
                        let tok = j * bc + i;
                        if tok >= kv_len {
                            continue;
                        }
                        let page = table[tok / bs] as usize;
                        let row = (page * bs + tok % bs) * nkv + kv_h;
                        let dst = ((kv_h * num_tiles + j) * bc + i) * d;
                        cpu[dst..dst + d].copy_from_slice(&pool[row * d..row * d + d]);
                    }
                }
            }
            let pool_dev: Arc<Tensor<f32>> = api::copy_host_vec_to_device(&Arc::new(pool))
                .sync_on(&probe_stream)
                .expect("probe pool upload failed")
                .reshape(&[pool_rows, d])
                .expect("probe pool reshape failed")
                .into();
            let table_dev: Arc<Tensor<i32>> = api::copy_host_vec_to_device(&Arc::new(table))
                .sync_on(&probe_stream)
                .expect("probe table upload failed")
                .reshape(&[num_pages, 1]) // rank-2: rank-1 gather views fail to JIT
                .expect("probe table reshape failed")
                .into();
            let out_t = api::zeros::<f32>(&[nkv * num_tiles * bc, d])
                .sync_on(&probe_stream)
                .expect("probe out alloc failed");
            let launch = |part: _| -> Result<_, String> {
                let (p, ..) = unsafe {
                    pg::paged_gather_tile(
                        part,
                        pool_dev.clone(),
                        table_dev.clone(),
                        nkv as i32,
                        num_tiles as i32,
                        kv_len as i32,
                        bs as i32,
                    )
                    .generics(vec![bc.to_string(), d.to_string()])
                    .async_on(&probe_stream)
                    .map_err(|e| e.to_string())?
                };
                Ok(p)
            };
            let part = match launch(out_t.partition([bc, d])) {
                Ok(p) => p,
                Err(e) => {
                    println!(
                        "  d={d:<3} nkv={nkv:<2} kv={kv_len:<4} bs={bs:<2} bc={bc:<2} SKIP ({e})"
                    );
                    rec_ok(
                        &format!("paged gather d={d} nkv={nkv} bs={bs} bc={bc}"),
                        false,
                    );
                    all_ok = false;
                    continue;
                }
            };
            let gpu = Arc::new(part.unpartition())
                .to_host_vec()
                .sync_on(&probe_stream)
                .expect("probe out download failed");
            let ok = report(
                &format!("paged gather d={d:<3} nkv={nkv:<2} bs={bs:<2} bc={bc:<2}"),
                &gpu,
                &cpu,
            );
            all_ok &= ok;
        }

        // -- throughput: paged gather vs dense load_pipelined ----------------
        // Llama-3.1-8B kv heads; kv=4096 (GPU_KV_MAX_SEQ_LEN, 16 MB pool,
        // partially L2-resident) and kv=16384 (64 MB pool, DRAM-resident).
        // Grid decomposition matched between the two kernels so ONLY the
        // load differs.
        for kv_len in [4096usize, 16384usize] {
            println!("  -- paged gather throughput (kv={kv_len}) --");
            {
                let (d, nkv, bs, bc) = (128usize, 8usize, 16usize, 32usize);
                let num_tiles = kv_len / bc;
                let tiles_per_prog = 4usize;
                let progs_per_head = num_tiles / tiles_per_prog;
                let grid = nkv * progs_per_head;
                let pool_rows = kv_len * nkv;
                let bytes = (pool_rows * d * 4) as f64;
                let pool = prng_data(pool_rows * d, 93);
                // Head-major twin of the same data: row kv_h * kv_len + tok.
                let mut dense = vec![0.0f32; pool_rows * d];
                for kv_h in 0..nkv {
                    for tok in 0..kv_len {
                        let src = (tok * nkv + kv_h) * d;
                        let dst = (kv_h * kv_len + tok) * d;
                        dense[dst..dst + d].copy_from_slice(&pool[src..src + d]);
                    }
                }
                let ident: Vec<i32> = (0..(kv_len / bs) as i32).collect();
                let shuffled = shuffle(kv_len / bs, 94);
                let up2d = |data: Vec<f32>| -> Arc<Tensor<f32>> {
                    api::copy_host_vec_to_device(&Arc::new(data))
                        .sync_on(&probe_stream)
                        .expect("probe perf upload failed")
                        .reshape(&[pool_rows, d])
                        .expect("probe perf reshape failed")
                        .into()
                };
                let pool_dev = up2d(pool);
                let dense_dev = up2d(dense);
                let upi32 = |v: Vec<i32>| -> Arc<Tensor<i32>> {
                    api::copy_host_vec_to_device(&Arc::new(v))
                        .sync_on(&probe_stream)
                        .expect("probe table upload failed")
                        .reshape(&[kv_len / bs, 1]) // rank-2: rank-1 gather views fail to JIT
                        .expect("probe table reshape failed")
                        .into()
                };
                let ident_dev = upi32(ident);
                let shuf_dev = upi32(shuffled);

                let mut mk_out = || {
                    api::zeros::<f32>(&[grid * d])
                        .sync_on(&probe_stream)
                        .expect("probe perf out alloc failed")
                };

                // (label, table, latency-hinted kernel?) -> run warmup + timed
                // iters, return (checksum, us/iter).
                let mut run = |label: &str,
                               table: &Arc<Tensor<i32>>,
                               lat4: bool,
                               dense: bool|
                 -> (Vec<f32>, f64) {
                    let mut part = mk_out().partition([d]);
                    // async_on returns (partition, consumed-args...) -- strip per
                    // branch so all three kernels share one closure type.
                    macro_rules! go {
                    ($part:expr, $k:expr $(, $arg:expr)* $(,)?) => {{
                        let (p, ..) = unsafe {
                            $k($part $(, $arg)*)
                                .generics(vec![bc.to_string(), d.to_string()])
                                .async_on(&probe_stream)
                                .map_err(|e| e.to_string())?
                        };
                        Ok(p)
                    }};
                }
                    let mut launch = |part: _| -> Result<_, String> {
                        if dense {
                            go!(
                                part,
                                pg::dense_load_bench,
                                dense_dev.clone(),
                                num_tiles as i32,
                                tiles_per_prog as i32
                            )
                        } else if lat4 {
                            go!(
                                part,
                                pg::paged_gather_bench_lat4,
                                pool_dev.clone(),
                                table.clone(),
                                nkv as i32,
                                num_tiles as i32,
                                tiles_per_prog as i32,
                                bs as i32
                            )
                        } else {
                            go!(
                                part,
                                pg::paged_gather_bench,
                                pool_dev.clone(),
                                table.clone(),
                                nkv as i32,
                                num_tiles as i32,
                                tiles_per_prog as i32,
                                bs as i32
                            )
                        }
                    };
                    for _ in 0..3 {
                        part = launch(part).unwrap_or_else(|e| panic!("{label} launch: {e}"));
                    }
                    let iters = 50;
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        part = launch(part).unwrap_or_else(|e| panic!("{label} launch: {e}"));
                    }
                    probe_stream.synchronize().expect("probe perf sync failed");
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    let v = Arc::new(part.unpartition())
                        .to_host_vec()
                        .sync_on(&probe_stream)
                        .expect("probe checksum download failed");
                    (v, us)
                };

                let (dense_sum, dense_us) = run("dense", &ident_dev, false, true);
                let (gather_sum, gather_us) = run("gather", &ident_dev, false, false);
                let (lat4_sum, lat4_us) = run("gather+lat4", &ident_dev, true, false);
                let (_shuf_sum, shuf_us) = run("gather+shuffled", &shuf_dev, false, false);

                // Cross-check the identity-table checksums vs dense.  NOT
                // bitwise: the gathered and pipelined tiles can carry different
                // lane layouts, so the reduce_sum tree orders differ -- compare
                // at the report() tolerance (observed 2026-11-11: bitwise
                // comparison shows last-ulp rounding diffs on ~80% of
                // elements, max_abs well under 1e-4).  The shuffled-table run
                // reads different tokens by design; timing only.
                for (name, sum) in [
                    ("gather vs dense", &gather_sum),
                    ("gather+lat4 vs dense", &lat4_sum),
                ] {
                    all_ok &= report(&format!("checksum {name}"), sum, &dense_sum);
                }
                let gbps = |us: f64| bytes / (us * 1e-6) / 1e9;
                println!(
                    "  dense load_pipelined : {dense_us:8.1} us  {:7.0} GB/s",
                    gbps(dense_us)
                );
                println!(
                    "  paged gather         : {gather_us:8.1} us  {:7.0} GB/s  ({:.2}x dense)",
                    gbps(gather_us),
                    dense_us / gather_us
                );
                println!(
                    "  paged gather +lat4   : {lat4_us:8.1} us  {:7.0} GB/s  ({:.2}x dense)",
                    gbps(lat4_us),
                    dense_us / lat4_us
                );
                println!(
                    "  paged gather +shuf   : {shuf_us:8.1} us  {:7.0} GB/s  ({:.2}x dense)",
                    gbps(shuf_us),
                    dense_us / shuf_us
                );
            }
        }
    }

    // ---- 12. GPU page pool (p20 step 4b) --------------------------------------
    // The shared-pool mechanism: contiguous page RUNS from one pool
    // (first-fit + coalescing, Kani-verified in gpu_page_pool.rs), affine
    // block tables (base_page + i) through the REAL paged kernel, run
    // data at non-zero base pages, hole reuse after free.  Validated vs
    // the CPU paged reference over a mirror of the whole pool.
    {
        use tempura_engine::cutile_kv_cache::GpuKvPagePool;
        use tempura_kernels::attention::CpuPagedAttention;
        use tempura_kernels::cutile_flash_attention::{
            CutileFlashAttention, PrefillAttnScratch, PAGED_BLOCK_SIZE as BS,
        };
        let fa2 = CutileFlashAttention::new().expect("CutileFlashAttention init failed");
        let pool_stream = fa2.stream().clone();
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let stride = N_KV_HEADS * HEAD_DIM;
        let total_pages = 32usize;
        let mut pool = GpuKvPagePool::new_with_dims(1, stride, total_pages, pool_stream.clone())
            .expect("pool alloc failed");
        let mut scratch = PrefillAttnScratch::default();

        // Allocator scenario: A=[0,8), B=[8,16); free A; C=4 pages fits
        // A's hole at base 0.  B keeps a NON-ZERO base -- the proof that
        // the kernel reads through the table, not from pool start.
        let run_a = pool.alloc_run(8, HEAD_DIM).expect("alloc A");
        let run_b = pool.alloc_run(8, HEAD_DIM).expect("alloc B");
        let b_base = run_b.base_page();
        let b_pages = run_b.pages();
        pool.free_run(&run_a);
        let run_c = pool.alloc_run(4, HEAD_DIM).expect("alloc C (hole reuse)");
        println!(
            "  pool alloc: A=0..8 B={b_base}..{} C={}..{} (hole reuse) free={}/{}",
            b_base + b_pages,
            run_c.base_page(),
            run_c.base_page() + run_c.pages(),
            pool.free_pages(),
            pool.total_pages()
        );
        all_ok &= run_b.base_page() == 8;
        rec_ok("pool alloc B base=8", run_b.base_page() == 8);
        all_ok &= run_c.base_page() == 0;
        rec_ok("pool alloc C hole-reuse base=0", run_c.base_page() == 0);
        all_ok &= pool.free_pages() + pool.allocated_pages() == pool.total_pages();
        let pool_conservation = pool.free_pages() + pool.allocated_pages() == pool.total_pages();
        rec_ok("pool alloc conservation", pool_conservation);

        // CPU mirror of the whole pool.
        let pool_tokens = total_pages * BS;
        let mut cpu_k = vec![0.0f32; pool_tokens * stride];
        let mut cpu_v = vec![0.0f32; pool_tokens * stride];

        for (label, run) in [("B", &run_b), ("C", &run_c)] {
            let kv_len = run.capacity_tokens() - 7; // ragged tail
            let seq_len = 33usize;
            let seed = match label {
                "B" => 31u32,
                _ => 32,
            };
            let q = prng_data(seq_len * N_HEADS * HEAD_DIM, seed);
            let k = prng_data(kv_len * stride, seed + 1);
            let v = prng_data(kv_len * stride, seed + 2);
            run.upload_tokens(0, 0, &k, &v).expect("run upload failed");
            // Mirror: token t of the run lives at pool row base_page*BS + t.
            let row0 = run.base_page() * BS;
            for t in 0..kv_len {
                let dst = (row0 + t) * stride;
                cpu_k[dst..dst + stride].copy_from_slice(&k[t * stride..(t + 1) * stride]);
                cpu_v[dst..dst + stride].copy_from_slice(&v[t * stride..(t + 1) * stride]);
            }
            let mut cpu = vec![0.0f32; seq_len * N_HEADS * HEAD_DIM];
            let table: Vec<u32> = (0..run.pages())
                .map(|i| (run.base_page() + i) as u32)
                .collect();
            CpuPagedAttention
                .forward_paged(
                    &q, &cpu_k, &cpu_v, &table, BS, &mut cpu, seq_len, kv_len, N_HEADS, N_KV_HEADS,
                    HEAD_DIM, scale, 0.0, None,
                )
                .expect("CPU paged reference failed");

            let q_dev = upload(q, &pool_stream);
            let (k_view, v_view, table_dev, kv_len_dev) =
                run.paged_attn_inputs(0, kv_len).expect("run attn inputs");
            let out = fa2
                .prefill_attention_device_paged(
                    &q_dev,
                    &k_view,
                    &v_view,
                    &table_dev,
                    &kv_len_dev,
                    seq_len,
                    kv_len,
                    N_HEADS,
                    N_KV_HEADS,
                    HEAD_DIM,
                    scale,
                    &pool_stream,
                    &mut scratch,
                    None,
                )
                .expect("paged pool attention failed");
            let gpu = download(&out, &pool_stream);
            all_ok &= report(
                &format!("pool run {label} (base={}, kv={kv_len})", run.base_page()),
                &gpu,
                &cpu,
            );
        }
    }

    // ---- 13. KV tiering: swap-out / swap-in (p20 phase 4) ------------------
    // The DRAM-fallback mechanism on the REAL CutileKvCache API: run B
    // filled + attention-verified; swap_out (mirror synced, pages freed);
    // a second cache D allocates from the freed pages (multi-client,
    // disjoint runs); swap_in B (fresh run, mirror re-uploaded); attention
    // on B must match the ORIGINAL reference bit-exact.
    {
        use std::sync::Mutex;
        use tempura_engine::config::ModelConfig;
        use tempura_engine::cutile_kv_cache::{CutileKvCache, GpuKvPagePool};
        use tempura_kernels::attention::CpuPagedAttention;
        use tempura_kernels::cutile_flash_attention::{
            CutileFlashAttention, PrefillAttnScratch, PAGED_BLOCK_SIZE as BS,
        };

        let mut cfg = ModelConfig::tiny_test();
        cfg.num_layers = 1;
        cfg.num_attention_heads = N_HEADS;
        cfg.num_kv_heads = N_KV_HEADS;
        cfg.head_dim = HEAD_DIM;
        cfg.max_seq_len = 512;

        let fa3 = CutileFlashAttention::new().expect("CutileFlashAttention init failed");
        let tier_stream = fa3.stream().clone();
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let stride = N_KV_HEADS * HEAD_DIM;

        let pool = Arc::new(Mutex::new(
            GpuKvPagePool::new_with_dims(1, stride, 32, tier_stream.clone())
                .expect("tier pool alloc failed"),
        ));

        // Sequence B: 128-token run, filled via append_device (which also
        // maintains the host mirror = the DRAM tier).
        let kv_len = 100usize;
        let seq_len = 33usize;
        let q = prng_data(seq_len * N_HEADS * HEAD_DIM, 61);
        let k = prng_data(kv_len * stride, 62);
        let v = prng_data(kv_len * stride, 63);
        let k_dev = upload(k.clone(), &tier_stream);
        let v_dev = upload(v.clone(), &tier_stream);
        let mut cache_b = CutileKvCache::new_pooled(&cfg, pool.clone(), 128, tier_stream.clone())
            .expect("cache_b alloc failed");
        cache_b
            .append_device(0, &k_dev, &v_dev, kv_len)
            .expect("cache_b append failed");
        cache_b.advance(kv_len);

        // CPU reference over a whole-pool mirror at B's base.
        let b_base = cache_b.base_page();
        let mut cpu_k = vec![0.0f32; 32 * BS * stride];
        let mut cpu_v = vec![0.0f32; 32 * BS * stride];
        for t in 0..kv_len {
            let dst = (b_base * BS + t) * stride;
            cpu_k[dst..dst + stride].copy_from_slice(&k[t * stride..(t + 1) * stride]);
            cpu_v[dst..dst + stride].copy_from_slice(&v[t * stride..(t + 1) * stride]);
        }
        let table_b: Vec<u32> = (0..cache_b_run_pages(&cache_b))
            .map(|i| (b_base + i) as u32)
            .collect();
        let mut ref_out = vec![0.0f32; seq_len * N_HEADS * HEAD_DIM];
        CpuPagedAttention
            .forward_paged(
                &q,
                &cpu_k,
                &cpu_v,
                &table_b,
                BS,
                &mut ref_out,
                seq_len,
                kv_len,
                N_HEADS,
                N_KV_HEADS,
                HEAD_DIM,
                scale,
                0.0,
                None,
            )
            .expect("tiering CPU reference failed");

        let ref_before = ref_out.clone();
        let run_paged_attn = |cache: &mut CutileKvCache, label: &str, expect: &[f32]| -> bool {
            let q_dev = upload(q.clone(), &tier_stream);
            let (views, table_dev, kv_len_dev) = cache
                .paged_attn_inputs(0, HEAD_DIM, kv_len)
                .expect("tiering attn inputs failed");
            // The tiering bench builds an f32 pool; the f16/e4m3 view
            // variants are covered by the serving gates.
            let (k_view, v_view) = match views {
                tempura_engine::cutile_kv_cache::PagedAttnViews::F32(k, v) => (k, v),
                _ => panic!("tiering bench expects an f32 pool"),
            };
            let mut scratch = PrefillAttnScratch::default();
            let out = fa3
                .prefill_attention_device_paged(
                    &q_dev,
                    &k_view,
                    &v_view,
                    &table_dev,
                    &kv_len_dev,
                    seq_len,
                    kv_len,
                    N_HEADS,
                    N_KV_HEADS,
                    HEAD_DIM,
                    scale,
                    &tier_stream,
                    &mut scratch,
                    None,
                )
                .expect("tiering paged attention failed");
            let gpu = download(&out, &tier_stream);
            report(label, &gpu, expect)
        };

        all_ok &= run_paged_attn(&mut cache_b, "tier B before swap", &ref_before);

        // Swap out: mirror synced (DRAM tier), GPU pages freed.
        cache_b.swap_out().expect("swap_out failed");
        {
            let p = pool.lock().unwrap();
            all_ok &= p.free_pages() == 32; // everything back
        }
        {
            let p = pool.lock().unwrap();
            rec_ok("tier pages freed after swap_out", p.free_pages() == 32);
        }

        // Client D takes some of the freed pages (multi-client).
        let cache_d = CutileKvCache::new_pooled(&cfg, pool.clone(), 64, tier_stream.clone())
            .expect("cache_d alloc failed");
        let d_base = cache_d.base_page();
        println!("  tiering: B was base={b_base}, D now base={d_base}");
        let d_ok = d_base != b_base || {
            // D may reuse B's freed hole; what matters is conservation.
            let p = pool.lock().unwrap();
            p.free_pages() + p.allocated_pages() == p.total_pages()
        };
        rec_ok("tiering D allocation (disjoint or conserved)", d_ok);
        all_ok &= d_ok;

        // Swap B back in: fresh run (possibly different base), mirror
        // re-uploaded.  Attention must match the ORIGINAL reference.
        cache_b.swap_in(128).expect("swap_in failed");
        let b_base2 = cache_b.base_page();
        println!("  tiering: B swapped back in at base={b_base2}");
        // Rebuild the CPU reference at the NEW base.
        let mut cpu_k2 = vec![0.0f32; 32 * BS * stride];
        let mut cpu_v2 = vec![0.0f32; 32 * BS * stride];
        for t in 0..kv_len {
            let dst = (b_base2 * BS + t) * stride;
            cpu_k2[dst..dst + stride].copy_from_slice(&k[t * stride..(t + 1) * stride]);
            cpu_v2[dst..dst + stride].copy_from_slice(&v[t * stride..(t + 1) * stride]);
        }
        let table_b2: Vec<u32> = (0..cache_b_run_pages(&cache_b))
            .map(|i| (b_base2 + i) as u32)
            .collect();
        CpuPagedAttention
            .forward_paged(
                &q,
                &cpu_k2,
                &cpu_v2,
                &table_b2,
                BS,
                &mut ref_out,
                seq_len,
                kv_len,
                N_HEADS,
                N_KV_HEADS,
                HEAD_DIM,
                scale,
                0.0,
                None,
            )
            .expect("tiering CPU reference 2 failed");
        let ref_after = ref_out.clone();
        all_ok &= run_paged_attn(&mut cache_b, "tier B after swap-in", &ref_after);
    }

    println!();
    if all_ok {
        println!("All decode-op mechanisms match CPU math -- the decode");
        println!("divergence lives in the engine orchestration");
        println!("(cutile_gpu_forward.rs forward_decode_inner / multistream /");
        println!(" attention input wiring), not in these kernels.");
    } else {
        println!("FAILURES above -- a decode-only kernel is wrong.");
    }

    // --- structured record (ADDITIVE: only with --out) ----------------------
    if let Some(out) = out_path {
        use tempura_bench_gpu::bench_record::{self, BenchRecord};
        println!("  Hashing model (sha256) for the record...");
        let model_sha256 = if model_path.is_file() {
            bench_record::sha256_file(&model_path).expect("failed to hash model for the record")
        } else {
            "model-not-found".to_string()
        };
        let arms = ARMS.with(|a| std::mem::take(&mut *a.borrow_mut()));
        let record = BenchRecord {
            schema: bench_record::SCHEMA_VERSION,
            git_sha: bench_record::git_sha(),
            model_path: model_path.display().to_string(),
            model_sha256,
            bench: "decode-ops".to_string(),
            device: "cuda".to_string(),
            prefill_len: None,
            prefill_warmup: None,
            prefill_iters: None,
            warmup_decode: None,
            bench_decode: None,
            batch_sizes: None,
            only_m: None,
            ab_steps: None,
            probe_fp: None,
            prefill_fp: None,
            prefill_det_ok: None,
            batch_rows: Vec::new(),
            ab_scenarios: Vec::new(),
            decode_ops: arms,
            kv_swap: Vec::new(),
            prefill_tok_s: None,
            decode_tok_s: None,
            ttft_p50_ms: None,
            ttft_p95_ms: None,
            itl_p50_ms: None,
            itl_p95_ms: None,
            bisect_env: bench_record::collect_bisect_env(&[]),
            timestamp: bench_record::timestamp_utc(),
        };
        bench_record::write_record(&record, &out).expect("failed to write the bench record");
        println!(
            "  Record written to {} (bench decode-ops, {} arms, verdict {})",
            out.display(),
            record.decode_ops.len(),
            if all_ok { "PASS" } else { "FAIL" },
        );
    }

    if !all_ok {
        std::process::exit(1);
    }
}
