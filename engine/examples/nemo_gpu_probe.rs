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
use std::ffi::CString;
use cutile::tensor::Tensor;
use std::sync::Arc;
use tempura_kernels::cutile_mxfp4::CutileMxfp4Gemm;

macro_rules! sym2 {
    ($t:ty, [$($n:literal),+]) => {{
        let name = CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
        assert!(!lib.is_null(), "dlopen failed");
        let mut found: Option<$t> = None;
        $(
            if found.is_none() {
                let c = CString::new($n).unwrap();
                let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
                if !p.is_null() {
                    found = Some(unsafe { std::mem::transmute(p) });
                }
            }
        )+
        found.expect("dlsym failed")
    }};
}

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
    // NEMO_PROBE_KNOWN=1: nibble 2 (E2M1=1.0 -> kv=2) + scale 127 (half
    // = 0.5) -> EVERY weight element decodes to exactly 1.0
    if std::env::var("NEMO_PROBE_KNOWN").is_ok() {
        let scale_byte: u8 = std::env::var("NEMO_PROBE_SCALE")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(127);
        let nib: u8 = std::env::var("NEMO_PROBE_NIBBLE")
            .ok()
            .and_then(|v| u8::from_str_radix(&v, 16).ok())
            .unwrap_or(2);
        let data_byte: u8 = nib | (nib << 4);
        for i in 0..blob.len() / 17 {
            blob[i * 17] = scale_byte;
            for j in 1..17 {
                blob[i * 17 + j] = data_byte;
            }
        }
    }

    // -- the routed activations + expert ids ------------------------------
    let onehot = std::env::var("NEMO_PROBE_ONEHOT").is_ok();
    let mut x_host = vec![0.0f32; R * K];
    if onehot {
        // x = e_0: output row r exposes W[e_r][nn][0] directly
        for r in 0..R {
            x_host[r * K] = 1.0;
        }
    } else {
        for v in x_host.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
        }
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
    let blob_dev =
        cuda_core::DeviceBuffer::<u32>::from_host(&stream, unsafe {
            std::slice::from_raw_parts(blob.as_ptr() as *const u32, blob_words)
        })
        .expect("blob alloc+H2D");
    let weights: Arc<Tensor<u32>> = Arc::new(unsafe {
        Tensor::borrow_raw_parts(
            blob_dev.cu_deviceptr(),
            ctx.clone(),
            vec![blob_words as i32],
            vec![1],
        )
    });
    let x_dev = cuda_core::DeviceBuffer::<f32>::from_host(&stream, &x_host).expect("x alloc+H2D");
    let x: Arc<Tensor<f32>> = Arc::new(unsafe {
        Tensor::borrow_raw_parts(
            x_dev.cu_deviceptr(),
            ctx.clone(),
            vec![(R * K) as i32],
            vec![1],
        )
    });
    let ids_dev =
        cuda_core::DeviceBuffer::<i32>::from_host(&stream, &ids_host).expect("ids alloc+H2D");
    let ids: Arc<Tensor<i32>> = Arc::new(unsafe {
        Tensor::borrow_raw_parts(
            ids_dev.cu_deviceptr(),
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
    if onehot {
        // per-element weight comparison for row 0, neurons 0..4
        for nn in 0..4.min(N) {
            println!(
                "  W[{}, {}]: got {:e} want {:e} ratio {:.6}",
                nn,
                "0",
                got[nn],
                expect[nn],
                if expect[nn] != 0.0 { got[nn] / expect[nn] } else { 0.0 }
            );
        }
        // block 0 of expert 1 row 0: the exact bytes both sides decode
        let b0 = &blob[(1 * N + 0) * K_BLOCKS * 17..][..17];
        println!("  block bytes: {:02x?}", b0);
        println!("  b0[0] dec={} hex={:02x} blob[13056] dec={}", b0[0], b0[0], blob[13056]);
        for nn in 0..2.min(N) {
            println!("  got[0..8] for nn={nn}: {:?}", &got[nn*N..nn*N+8].to_vec());
        }
        println!(
            "  scale={} half={:e} qs0={:02x} lo_kv={} hi_kv={}",
            b0[0],
            tempura_kernels::mxfp4::ue8m0_to_f32(b0[0]) * 0.5,
            b0[1],
            tempura_kernels::ggml::iq_tables::KVALUES_MXFP4[(b0[1] & 0xF) as usize],
            tempura_kernels::ggml::iq_tables::KVALUES_MXFP4[(b0[1] >> 4) as usize],
        );
    }
    if max_rel > 1e-4 || max_abs.is_nan() {
        println!("FAIL: mxfp4_rows_gemm diverges from the ggml-faithful reference");
        std::process::exit(1);
    }
    println!("PASS: mxfp4_rows_gemm matches the reference class");

    // -- the GGUF-over-HMM arm: the REAL expert blob through the RAW host
    // VA (no registration -- the GB10's unified addressing), SM-side reads.
    if let Ok(gguf_path) = std::env::var("NEMO_PROBE_GGUF") {
        use cuda_core::CudaContext;
        let file = std::fs::File::open(&gguf_path).expect("open gguf");
        let map = unsafe { memmap2::MmapOptions::new().map(&file).expect("mmap") };
        println!("gguf mmapped {} bytes; raw VA {:#x}", map.len(), map.as_ptr() as usize);
        // the layer-3 up blob: parse via the loader to get the expert-0 ptr
        let loader = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(std::path::Path::new(&gguf_path))
            .expect("loader");
        let cfg = loader.config.clone();
        let qw = loader.to_quantized_weights();
        let nx = cfg.nemochonk.as_ref().unwrap();
        let (dtype, e0) = qw
            .get_typed("model.layers.3.mlp.experts.0.up_proj.weight")
            .expect("expert tensor");
        println!(
            "layer.3 experts.0.up: dtype={:?} len={}",
            dtype,
            e0.len()
        );
        // ONE FULL expert (4096 rows) -- the timing arm launches N=4096
        // rows, so the copied blob must cover them (the earlier 512-row
        // copy caused OOB reads: bounds warnings, then 719)
        const E: usize = 1;
        const N: usize = 4096;
        let k_lat = nx.moe_latent; // 768
        let kb_lat = k_lat / 32;
        // blob byte range for E experts
        let blob_base = e0.as_ptr();
        let blob_bytes = E * N * kb_lat * 17;
        // x: one-hot row 0 (element 0) + random row 1
        let mut x_host = vec![0.0f32; 2 * k_lat];
        x_host[0] = 1.0;
        for k in 0..k_lat {
            x_host[k_lat + k] = (k as f32 * 0.37).sin();
        }
        let ids_host: Vec<i32> = vec![0, 0];
        // (the raw-VA kernel arm was REMOVED: the probe ladder proved SMs
        // cannot dereference unregistered host VAs -- core dump; the
        // registered staging copy below is the ship path)

        // -- decode-shape timing over the registered staging copy ----------
        // (this arm ran before the staging copy existed; re-point the
        // weights view at a REGISTERED anon copy of the same blob bytes
        // to time the kernel as the bridge runs it)
        // THREE experts staged (slack beyond the tested e=1 -- the
        // boundary-crash discriminator)
        const E2: usize = 3;
        let e2_bytes = E2 * 4096 * 24 * 17;
        let reg_bytes = e2_bytes + (64 * 1024);
        let reg_buf = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                reg_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if p == libc::MAP_FAILED {
                println!("timing arm: anon mmap failed");
                return;
            }
            p as *mut u8
        };
        let blob_bytes = e2_bytes;
        let sym_reg: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32 =
            sym2!(unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
                  ["cuMemHostRegister_v2", "cuMemHostRegister"]);
        let sym_gdp: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32 =
            sym2!(unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
                  ["cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer"]);
        // REGISTER FIRST (zero pages), WRITE SECOND -- the composite
        // protocol; registering pre-written pages races the device PTEs
        let rc = unsafe { sym_reg(reg_buf as *mut _, blob_bytes, 0x2) };
        println!("timing arm: register rc={rc}");
        if rc == 0 {
            let part = 4096 * 24 * 17;
            for e in 0..E2 {
                unsafe {
                    let src = blob_base.add(e * part);
                    std::ptr::copy_nonoverlapping(src, reg_buf.add(e * part), part);
                }
            }
        }
        if rc == 0 {
            // VERIFY the kernel over the REGISTERED buffer (the ship path --
            // the synthetic-blob arms used cudaMalloc'd device memory and
            // never exercised the DEVICEMAP read path). NEMO_PROBE_NO_RAW=1
            // skips it (the allocating-rows_gemm path has an unrelated
            // async-fault flake on this driver; the pooled bridge path and
            // the repacked verify below are unaffected).
            if std::env::var("NEMO_PROBE_NO_RAW").is_err() {
                let w_view: Arc<Tensor<u32>> = Arc::new(unsafe {
                    Tensor::borrow_raw_parts(reg_buf as u64, ctx.clone(), vec![(blob_bytes / 4) as i32], vec![1])
                });
                let mut xt = vec![0.0f32; 2 * 768];
                for k in 0..768 {
                    xt[k] = (k as f32 * 0.21).sin() * 0.5;
                    xt[768 + k] = (k as f32 * 0.13).cos();
                }
                // NEMO_PROBE_E1=1 -> ids [0,1]; default [0,0] (the
                // e-value vs buffer-size discriminator)
                let ids_t: Vec<i32> = if std::env::var("NEMO_PROBE_E1").is_ok() {
                    vec![0, 1]
                } else {
                    vec![0, 0]
                };
                let x_dev = cuda_core::DeviceBuffer::<f32>::from_host(&stream, &xt).unwrap();
                let x_v: Arc<Tensor<f32>> = Arc::new(unsafe {
                    Tensor::borrow_raw_parts(x_dev.cu_deviceptr(), ctx.clone(), vec![(2 * 768) as i32], vec![1])
                });
                let ids_dev = cuda_core::DeviceBuffer::<i32>::from_host(&stream, &ids_t).unwrap();
                let ids_v: Arc<Tensor<i32>> = Arc::new(unsafe {
                    Tensor::borrow_raw_parts(ids_dev.cu_deviceptr(), ctx.clone(), vec![2], vec![1])
                });
                eprintln!("verify: launching");
                let out = gemm.rows_gemm(&x_v, &w_view, &ids_v, 2, 4096, 768).expect("verify rows_gemm");
                eprintln!("verify: kernel done");
                let got = out.clone().to_host_vec().sync_on(&stream).unwrap();
                eprintln!("verify: d2h done");
                // CPU reference from the SAME registered host bytes (host side)
                use tempura_kernels::ggml::blocks::BlockMxfp4;
                let blocks: &[BlockMxfp4] = unsafe {
                    std::slice::from_raw_parts(reg_buf as *const BlockMxfp4, blob_bytes / 17)
                };
                let mut deq = vec![0.0f32; 768];
                let mut expect = vec![0.0f32; 2 * 4096];
                for (r, &e) in ids_t.iter().enumerate() {
                    let e = e as usize;
                    for nn in 0..4096 {
                        let rb = &blocks[(e * 4096 + nn) * 24..(e * 4096 + nn + 1) * 24];
                        tempura_kernels::ggml::dequantize::dequantize_row_mxfp4(rb, &mut deq);
                        let mut acc = 0.0f64;
                        for k in 0..768 {
                            acc += (deq[k] * xt[r * 768 + k]) as f64;
                        }
                        expect[r * 4096 + nn] = acc as f32;
                    }
                }
                let mut max_rel = 0.0f32;
                let mut worst = 0usize;
                let mut n_zero_got = 0usize;
                let mut n_doubled = 0usize;
                for i in 0..2 * 4096 {
                    let d = (got[i] - expect[i]).abs();
                    let rel = d / expect[i].abs().max(1e-3);
                    if rel > max_rel {
                        max_rel = rel;
                        worst = i;
                    }
                    if got[i] == 0.0 && expect[i].abs() > 1e-6 {
                        n_zero_got += 1;
                    }
                    if (got[i] - 2.0 * expect[i]).abs() < 1e-6 {
                        n_doubled += 1;
                    }
                }
                println!("registered-buffer verify: max_rel={max_rel:.3e} worst={worst} (row {} nn {}) zero_got={n_zero_got} doubled={n_doubled}", worst / 4096, worst % 4096);
                println!("  worst got={:.6e} expect={:.6e}", got[worst], expect[worst]);
                // per-row-block pattern: count mismatches per 512-neuron chunk
                let mut by_chunk = vec![0usize; 8];
                for i in 0..2 * 4096 {
                    let d = (got[i] - expect[i]).abs();
                    if d > 1e-5 * expect[i].abs().max(1e-3) {
                        by_chunk[(i % 4096) / 512] += 1;
                    }
                }
                println!("  mismatches per 512-chunk: {by_chunk:?}");
                println!("  got[0..4] = {:?}", &got[..4]);
                println!("  expect[0..4] = {:?}", &expect[..4]);
                // driver-copy view: cuMemcpyDtoH through the registered dptr
                {
                    let memcpy_dtoh: unsafe extern "C" fn(*mut std::ffi::c_void, u64, usize) -> i32 =
                        sym2!(unsafe extern "C" fn(*mut std::ffi::c_void, u64, usize) -> i32,
                              ["cuMemcpyDtoH_v2", "cuMemcpyDtoH"]);
                    let mut dptr2 = 0u64;
                    let rc2 = unsafe { get_dev_ptr_of(&mut dptr2, reg_buf as *mut _) };
                    println!("  get_dev_ptr rc={rc2} dptr={dptr2:#x}");
                    let mut buf = vec![0u8; 64];
                    let rc3 = unsafe { memcpy_dtoh(buf.as_mut_ptr() as *mut _, dptr2, 64) };
                    let host_first: Vec<u8> = (0..64)
                        .map(|i| unsafe { *reg_buf.add(i) })
                        .collect();
                    println!(
                        "  DtoH rc={rc3} match={} (dev {:02x?} host {:02x?})",
                        buf == host_first,
                        &buf[..8],
                        &host_first[..8]
                    );
                }
                if max_rel > 1e-4 {
                    println!("FAIL: the kernel over the REGISTERED buffer diverges -- the DEVICEMAP read path is the bug");
                    std::process::exit(1);
                }
                println!("PASS: the registered-buffer read path is faithful");
            }
            let weights: Arc<Tensor<u32>> = Arc::new(unsafe {
                Tensor::borrow_raw_parts(reg_buf as u64, ctx.clone(), vec![(blob_bytes / 4) as i32], vec![1])
            });
            // up: R=10 N=4096 K=768 ; down: R=10 N=768 K=4096
            let mut xt = vec![0.0f32; 10 * 4096];
            for (i, v) in xt.iter_mut().enumerate() {
                *v = (i as f32 * 0.11).sin();
            }
            let ids_t: Vec<i32> = vec![0; 10];
            let x_dev = cuda_core::DeviceBuffer::<f32>::from_host(&stream, &xt).unwrap();
            let x_t: Arc<Tensor<f32>> = Arc::new(unsafe {
                Tensor::borrow_raw_parts(x_dev.cu_deviceptr(), ctx.clone(), vec![(10 * 4096) as i32], vec![1])
            });
            let ids_dev = cuda_core::DeviceBuffer::<i32>::from_host(&stream, &ids_t).unwrap();
            let ids_v: Arc<Tensor<i32>> = Arc::new(unsafe {
                Tensor::borrow_raw_parts(ids_dev.cu_deviceptr(), ctx.clone(), vec![10], vec![1])
            });
            for (r, n, k, label) in [(10usize, 4096usize, 768usize, "up"), (10, 768, 4096, "down")] {
                // warmup (JIT)
                let _ = gemm.rows_gemm(&x_t, &weights, &ids_v, r, n, k);
                let t0 = std::time::Instant::now();
                let iters = 20;
                for _ in 0..iters {
                    let _ = gemm.rows_gemm(&x_t, &weights, &ids_v, r, n, k);
                }
                let per = t0.elapsed() / iters;
                println!("timing {label}: R={r} N={n} K={k}: {per:?}/launch");
            }
            // the FULL bridge chain as moe_experts runs it: pageable H2D ->
            // up -> pageable D2H -> clamp -> H2D -> down -> pageable D2H
            {
                let n = 4096usize;
                let k = 768usize;
                let mut x_host = vec![0.0f32; 10 * k];
                for (i, v) in x_host.iter_mut().enumerate() {
                    *v = (i as f32 * 0.11).sin();
                }
                let ids_host: Vec<i32> = vec![0; 10];
                let x_pool =
                    cuda_core::DeviceBuffer::<f32>::from_host(&stream, &x_host).unwrap();
                let act_pool = cuda_core::DeviceBuffer::<f32>::from_host(
                    &stream,
                    &vec![0.0f32; 10 * 4096],
                )
                .unwrap();
                let routed_pool = cuda_core::DeviceBuffer::<f32>::from_host(
                    &stream,
                    &vec![0.0f32; 10 * 768],
                )
                .unwrap();
                let mk_view = |buf: &cuda_core::DeviceBuffer<f32>, len: usize| -> Tensor<f32> {
                    unsafe {
                        Tensor::borrow_raw_parts(
                            buf.cu_deviceptr(),
                            ctx.clone(),
                            vec![len as i32],
                            vec![1],
                        )
                    }
                };
                let x_v = mk_view(&x_pool, 10 * k);
                let act_v = mk_view(&act_pool, 10 * 4096);
                let routed_v = mk_view(&routed_pool, 10 * 768);
                let ids_arc: Arc<Tensor<i32>> = Arc::new(mk_view_i32(&ids_dev_for(&stream, &ids_host), &ctx));
                let mut acc = std::time::Duration::ZERO;
                let mut t_h2d = std::time::Duration::ZERO;
                let mut t_up = std::time::Duration::ZERO;
                let mut t_d2h = std::time::Duration::ZERO;
                let mut t_clamp = std::time::Duration::ZERO;
                let mut t_down = std::time::Duration::ZERO;
                for _it in 0..20 {
                    let t0 = std::time::Instant::now();
                    // pack + pageable H2D (exactly as the bridge)
                    let mut xh = Vec::with_capacity(10 * k);
                    for t in 0..10 {
                        xh.extend_from_slice(&x_host[t * k..(t + 1) * k]);
                    }
                    unsafe {
                        cuda_core::memcpy_htod_async::<f32>(
                            x_pool.cu_deviceptr(),
                            xh.as_ptr(),
                            10 * k,
                            &stream,
                        )
                        .unwrap();
                    }
                    let t1 = std::time::Instant::now();
                    let x_arc: Arc<Tensor<f32>> = Arc::new(mk_view(&x_pool, 10 * k));
                    let up = gemm
                        .rows_gemm_into(&act_v, &x_arc, &weights, &ids_arc, 10, n, k)
                        .unwrap();
                    let t2 = std::time::Instant::now();
                    let mut act = up.clone().to_host_vec().sync_on(&stream).unwrap();
                    let t3 = std::time::Instant::now();
                    for a in act.iter_mut() {
                        *a = a.tanh();
                    }
                    let t4 = std::time::Instant::now();
                    unsafe {
                        cuda_core::memcpy_htod_async::<f32>(
                            act_pool.cu_deviceptr(),
                            act.as_ptr(),
                            10 * 4096,
                            &stream,
                        )
                        .unwrap();
                    }
                    let up_arc: Arc<Tensor<f32>> = Arc::new(mk_view(&act_pool, 10 * 4096));
                    let down = gemm
                        .rows_gemm_into(&routed_v, &up_arc, &weights, &ids_arc, 10, 768, 4096)
                        .unwrap();
                    let routed = down.clone().to_host_vec().sync_on(&stream).unwrap();
                    let t5 = std::time::Instant::now();
                    acc += t5 - t0;
                    t_h2d += (t1 - t0) + (t4 - t3);
                    t_up += t2 - t1;
                    t_d2h += (t3 - t2) + (t5 - t4 - (t4 - t3).mul_f64(0.0));
                    t_clamp += t4 - t3;
                    t_down += t5 - t4;
                    let _ = routed;
                }
                let d = |t: std::time::Duration| t / 20;
                println!(
                    "bridge chain (pageable): {:?}/layer-iter | h2d {:?} | up {:?} | d2h {:?} | clamp {:?} | down {:?}",
                    d(acc), d(t_h2d), d(t_up), d(t_d2h), d(t_clamp), d(t_down)
                );
            }

                // -- the repacked-kernel verify (the accurate tier's kernel
                // over the repacked layout, vs the CPU dequant reference) --
                // self-contained: own repacked buffer, own registration
                {
                    let row_b = 24 * 17;
                    let data_b = 24 * 16;
                    let rep_bytes = E2 * 4096 * row_b;
                    let rep = unsafe {
                        let p = libc::mmap(
                            std::ptr::null_mut(),
                            rep_bytes + (64 * 1024),
                            libc::PROT_READ | libc::PROT_WRITE,
                            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                            -1,
                            0,
                        );
                        if p == libc::MAP_FAILED {
                            println!("repacked verify: mmap failed");
                            std::process::exit(1);
                        }
                        p as *mut u8
                    };
                    let rc_r = unsafe { sym_reg(rep as *mut _, rep_bytes, 0x2) };
                    if rc_r == 0 {
                        for e in 0..E2 {
                            for n_i in 0..4096usize {
                                let src = unsafe {
                                    std::slice::from_raw_parts(reg_buf.add((e * 4096 + n_i) * row_b), row_b)
                                };
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(rep.add((e * 4096 + n_i) * row_b), row_b)
                                };
                                for b in 0..24 {
                                    dst[b * 16..b * 16 + 16].copy_from_slice(&src[b * 17 + 1..b * 17 + 17]);
                                    dst[data_b + b] = src[b * 17];
                                }
                            }
                        }
                        let flat: Arc<Tensor<u32>> = Arc::new(unsafe {
                            Tensor::borrow_raw_parts(rep as u64, ctx.clone(), vec![(rep_bytes / 4) as i32], vec![1])
                        });
                        let mut xt = vec![0.0f32; 2 * 768];
                        for k in 0..768 {
                            xt[k] = (k as f32 * 0.21).sin() * 0.5;
                            xt[768 + k] = (k as f32 * 0.13).cos();
                        }
                        let ids_t: Vec<i32> = vec![0, 1];
                        let x_dev = cuda_core::DeviceBuffer::<f32>::from_host(&stream, &xt).unwrap();
                        let x_v2: Arc<Tensor<f32>> = Arc::new(unsafe {
                            Tensor::borrow_raw_parts(x_dev.cu_deviceptr(), ctx.clone(), vec![(2 * 768) as i32], vec![1])
                        });
                        let ids_dev2 = cuda_core::DeviceBuffer::<i32>::from_host(&stream, &ids_t).unwrap();
                        let ids_v2: Arc<Tensor<i32>> = Arc::new(unsafe {
                            Tensor::borrow_raw_parts(ids_dev2.cu_deviceptr(), ctx.clone(), vec![2], vec![1])
                        });
                        let out_pool = cuda_core::DeviceBuffer::<f32>::from_host(&stream, &vec![0.0f32; 2 * 4096]).unwrap();
                        let out_v2: Tensor<f32> = unsafe {
                            Tensor::borrow_raw_parts(out_pool.cu_deviceptr(), ctx.clone(), vec![(2 * 4096) as i32], vec![1])
                        };
                        let out2 = gemm
                            .rows_gemm_repacked_into(&out_v2, &x_v2, &flat, &ids_v2, 2, 4096, 768)
                            .expect("repacked rows_gemm");
                        let got2 = out2.clone().to_host_vec().sync_on(&stream).unwrap();
                        use tempura_kernels::ggml::blocks::BlockMxfp4;
                        let mut deq2 = vec![0.0f32; 32];
                        let mut expect2 = vec![0.0f32; 2 * 4096];
                        for (r, &e) in ids_t.iter().enumerate() {
                            let e = e as usize;
                            for nn in 0..4096 {
                                let row_base = (e * 4096 + nn) * row_b;
                                let row = unsafe {
                                    std::slice::from_raw_parts(rep.add(row_base), row_b)
                                };
                                let mut blk_bytes = [0u8; 17];
                                for b in 0..24 {
                                    blk_bytes[0] = row[data_b + b];
                                    blk_bytes[1..17].copy_from_slice(&row[b * 16..b * 16 + 16]);
                                    let rb = unsafe {
                                        std::slice::from_raw_parts(
                                            &blk_bytes as *const u8 as *const BlockMxfp4,
                                            1,
                                        )
                                    };
                                    tempura_kernels::ggml::dequantize::dequantize_row_mxfp4(rb, &mut deq2);
                                    for k in 0..32 {
                                        expect2[r * 4096 + nn] += deq2[k] * xt[r * 768 + b * 32 + k];
                                    }
                                }
                            }
                        }
                        let mut max_rel2 = 0.0f32;
                        let mut worst2 = 0usize;
                        for i in 0..2 * 4096 {
                            let d = (got2[i] - expect2[i]).abs();
                            let rel = d / expect2[i].abs().max(1e-2);
                            if rel > max_rel2 {
                                max_rel2 = rel;
                                worst2 = i;
                            }
                        }
                        println!(
                            "repacked verify: max_rel={max_rel2:.3e} worst={worst2} (row {} nn {})",
                            worst2 / 4096,
                            worst2 % 4096
                        );
                        println!("  worst got={:.6e} expect={:.6e}", got2[worst2], expect2[worst2]);
                        let a: Vec<String> = got2[..4].iter().map(|v| format!("{v:.6}")).collect();
                        let b: Vec<String> = expect2[..4].iter().map(|v| format!("{v:.6}")).collect();
                        println!("  got[0..4]=[{}] expect[0..4]=[{}]", a.join(","), b.join(","));
                    }
                }

        }
    }
}

fn get_dev_ptr_of(out: &mut u64, p: *mut std::ffi::c_void) -> i32 {
    unsafe {
        let name = CString::new("libcuda.so.1").unwrap();
        let lib = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
        let c = CString::new("cuMemHostGetDevicePointer_v2").unwrap();
        let s = libc::dlsym(lib, c.as_ptr());
        if s.is_null() {
            let c2 = CString::new("cuMemHostGetDevicePointer").unwrap();
            let s2 = libc::dlsym(lib, c2.as_ptr());
            let f: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32 =
                unsafe { std::mem::transmute(s2) };
            return f(out, p, 0);
        }
        let f: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32 =
            unsafe { std::mem::transmute(s) };
        f(out, p, 0)
    }
}

fn mk_view_i32(
    buf: &cuda_core::DeviceBuffer<i32>,
    ctx: &std::sync::Arc<cuda_core::Context>,
) -> Tensor<i32> {
    unsafe {
        Tensor::borrow_raw_parts(buf.cu_deviceptr(), ctx.clone(), vec![buf.len() as i32], vec![1])
    }
}

fn ids_dev_for(
    stream: &cuda_core::Stream,
    ids: &[i32],
) -> cuda_core::DeviceBuffer<i32> {
    cuda_core::DeviceBuffer::<i32>::from_host(stream, ids).unwrap()
}
