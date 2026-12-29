//! #50 rung 2 — the MXFP4 grouped rows-GEMV correctness probe.
//!
//! Builds a synthetic `[E, N, K]` blob of RANDOM GGML-layout MXFP4 bytes
//! (random nibbles + random UE8M0 scales exercise every decode path --
//! quantized-realistic data would not), runs
//! `CutileMxfp4Gemm::rows_gemm` over R routed slots with device-loaded
//! expert ids, and compares against the ggml-faithful CPU reference
//! (`ggml::dequantize::dequantize_row_mxfp4` + an f64 dot). The f32
//! accumulation order differs (reassociation only), so the gate is a
//! 1e-4 relative band at dot magnitudes that cancel.
//!
//! Usage: nemo_gpu_probe (needs a GPU; the cuTile JIT targets the local
//! arch -- sm_120a on fishtank, sm_121 on the GB10s).

use cuda_core::CudaContext;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use std::sync::Arc;
use tempura_engine::weights::QuantizedWeights;
use tempura_kernels::cutile_mxfp4::CutileMxfp4Gemm;

fn main() {
    // shapes: E experts, N outputs, K inputs; K_BLOCKS = K/32 must be %4
    const E: usize = 4;
    const N: usize = 96;
    const K: usize = 256;
    const K_BLOCKS: usize = K / 32;
    const R: usize = 6; // routed slots (2 tokens x 3 top-k)

    let device = cuda_core::Device::new(0).expect("no CUDA device");
    let ctx = device.primary_context().expect("primary ctx");
    let stream = ctx.new_stream().expect("stream");
    let gemm = CutileMxfp4Gemm::from_stream(stream.clone());

    // -- synthetic blob: random bytes (valid MXFP4 by construction) -------
    let blob_bytes = E * N * K_BLOCKS * tempura_kernels::ggml::blocks::BLOCK_MXFP4_SIZE;
    let mut blob = vec![0u8; blob_bytes];
    let mut seed = 0x5EED_u64;
    for b in blob.iter_mut() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (seed >> 33) as u8;
    }
    // zero out the reserved-scale region? NONE: UE8M0 e=255 is NaN-class;
    // ggml's half table gives 2^127 -- finite. Random bytes are fine, but
    // clamp scale bytes to a sane band so the reference dot stays finite
    // in magnitude for the relative gate (0..=200 covers denormals too).
    for i in 0..blob.len() / 17 {
        blob[i * 17] = blob[i * 17] % 201;
    }

    // -- the routed activations + expert ids ------------------------------
    let mut x_host = vec![0.0f32; R * K];
    for v in x_host.iter_mut() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *v = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
    }
    let ids_host: Vec<i32> = vec![1, 3, 0, 2, 3, 1];

    // -- the CPU reference (ggml-faithful dequant + f64 dot) ---------------
    use tempura_kernels::ggml::blocks::BlockMxfp4;
    let blob_blocks: &[BlockMxfp4] = unsafe {
        std::slice::from_raw_parts(blob.as_ptr() as *const BlockMxfp4, blob_bytes / 17)
    };
    let mut deq = vec![0.0f32; K];
    let mut expect = vec![0.0f32; R * N];
    for (r, &e) in ids_host.iter().enumerate() {
        let e = e as usize;
        for nn in 0..N {
            let row_blocks = &blob_blocks[(e * N + nn) * K_BLOCKS..(e * N + nn + 1) * K_BLOCKS];
            tempura_kernels::ggml::dequantize::dequantize_row_mxfp4(row_blocks, &mut deq);
            let mut acc = 0.0f64;
            for k in 0..K {
                acc += (deq[k] * x_host[r * K + k]) as f64;
            }
            expect[r * N + nn] = acc as f32;
        }
    }

    // -- upload + run the kernel ------------------------------------------
    let blob_words = blob_bytes / 4;
    let blob_dev = {
        let t = cuda_core::DeviceBuffer::<u32>::new(&ctx, blob_words).expect("blob alloc");
        unsafe {
            cuda_core::memcpy_htod_async::<u32>(
                t.device_pointer().cu_deviceptr(),
                blob.as_ptr() as *const u32,
                blob_words,
                &stream,
            )
        }
        .expect("blob H2D");
        t
    };
    let weights: Arc<Tensor<u32>> = Arc::new(unsafe {
        Tensor::borrow_raw_parts(
            blob_dev.device_pointer().cu_deviceptr(),
            ctx.clone(),
            vec![blob_words as i32],
            vec![1],
        )
    });
    let x_dev = cuda_core::DeviceBuffer::<f32>::new(&ctx, R * K).expect("x alloc");
    unsafe {
        cuda_core::memcpy_htod_async::<f32>(
            x_dev.device_pointer().cu_deviceptr(),
            x_host.as_ptr(),
            R * K,
            &stream,
        )
    }
    .expect("x H2D");
    let x: Arc<Tensor<f32>> = Arc::new(unsafe {
        Tensor::borrow_raw_parts(
            x_dev.device_pointer().cu_deviceptr(),
            ctx.clone(),
            vec![(R * K) as i32],
            vec![1],
        )
    });
    let ids_dev = cuda_core::DeviceBuffer::<i32>::new(&ctx, R).expect("ids alloc");
    unsafe {
        cuda_core::memcpy_htod_async::<i32>(
            ids_dev.device_pointer().cu_deviceptr(),
            ids_host.as_ptr(),
            R,
            &stream,
        )
    }
    .expect("ids H2D");
    let ids: Arc<Tensor<i32>> = Arc::new(unsafe {
        Tensor::borrow_raw_parts(
            ids_dev.device_pointer().cu_deviceptr(),
            ctx.clone(),
            vec![R as i32],
            vec![1],
        )
    });

    let t0 = std::time::Instant::now();
    let out = gemm
        .rows_gemm(&x, &weights, &ids, R, N, K)
        .expect("rows_gemm");
    let got = out.clone().to_host_vec().sync_on(&stream).expect("D2H");
    println!("kernel ran in {:.3?} (JIT incl.)", t0.elapsed());

    // -- compare ------------------------------------------------------------
    let mut max_rel = 0.0f32;
    let mut max_abs = 0.0f32;
    let mut worst = 0usize;
    for i in 0..R * N {
        let d = (got[i] - expect[i]).abs();
        let rel = d / expect[i].abs().max(1e-3);
        if rel > max_rel {
            max_rel = rel;
            worst = i;
        }
        max_abs = max_abs.max(d);
    }
    println!(
        "probe: R={R} N={N} K={K} E={E} max_abs={max_abs:.3e} max_rel={max_rel:.3e} (worst idx {worst}: got {:.6} want {:.6})",
        got[worst], expect[worst]
    );
    if max_rel > 1e-4 || max_abs.is_nan() {
        println!("FAIL: mxfp4_rows_gemm diverges from the ggml-faithful reference");
        std::process::exit(1);
    }
    println!("PASS: mxfp4_rows_gemm matches the reference class");
    let _ = QuantizedWeights::default();
}
