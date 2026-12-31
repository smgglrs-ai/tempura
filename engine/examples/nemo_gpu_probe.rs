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
use cutile::prelude::{DeviceOp, IntoPartition, TileKernel, ToHostVec};
use cutile::tensor::Tensor;
use std::ffi::CString;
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

    // #50 rung 3 — the L2-hot mma_grouped discriminator (NEMO_PROBE_BW=1):
    // the SAME kernel against expert weights laid out anon+DEVICEMAP vs
    // cudaMalloc'd, cold and L2-hot, at the recorded decode shapes.
    if std::env::var("NEMO_PROBE_BW").is_ok() {
        bw_ladder(&gemm, &stream, &ctx);
        return;
    }

    // #50 rung 6 — the LAYOUT MATRIX (NEMO_PROBE_LAYOUT=1): the rung-2/5
    // kernel classes (the kpar8_db Q6K GEMV, the row-selective activation
    // tail) against reg / comp / dev memory — the TP design freeze's
    // reg-vs-dev re-measure at the classes the engine runs today.
    if std::env::var("NEMO_PROBE_LAYOUT").is_ok() {
        layout_matrix(&gemm, &stream, &ctx);
        return;
    }

    // #50 rung 3 rung 1 — the GDP projection-GEMV bandwidth + numerics
    // probe (NEMO_PROBE_GDP=1): gdp_proj_gemm over Q8_0-repacked rows at
    // the recorded decode shapes (concat n=18528 k=3072; o_proj n=3072
    // k=1536), ROWS x C sweep, event-timed per launch; numerics vs the
    // CPU f64 reference on sampled rows (the cancellation-aware band).
    if std::env::var("NEMO_PROBE_GDP").is_ok() {
        gdp_probe(&stream);
        return;
    }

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
    let blob_blocks: &[BlockMxfp4] =
        unsafe { std::slice::from_raw_parts(blob.as_ptr() as *const BlockMxfp4, blob_bytes / 17) };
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
    let blob_dev = cuda_core::DeviceBuffer::<u32>::from_host(&stream, unsafe {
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
        Tensor::borrow_raw_parts(ids_dev.cu_deviceptr(), ctx.clone(), vec![R as i32], vec![1])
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
                if expect[nn] != 0.0 {
                    got[nn] / expect[nn]
                } else {
                    0.0
                }
            );
        }
        // block 0 of expert 1 row 0: the exact bytes both sides decode
        let b0 = &blob[(1 * N + 0) * K_BLOCKS * 17..][..17];
        println!("  block bytes: {:02x?}", b0);
        println!(
            "  b0[0] dec={} hex={:02x} blob[13056] dec={}",
            b0[0], b0[0], blob[13056]
        );
        for nn in 0..2.min(N) {
            println!(
                "  got[0..8] for nn={nn}: {:?}",
                &got[nn * N..nn * N + 8].to_vec()
            );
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
        println!(
            "gguf mmapped {} bytes; raw VA {:#x}",
            map.len(),
            map.as_ptr() as usize
        );
        // the layer-3 up blob: parse via the loader to get the expert-0 ptr
        let loader = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(
            std::path::Path::new(&gguf_path),
        )
        .expect("loader");
        let cfg = loader.config.clone();
        let qw = loader.to_quantized_weights();
        let nx = cfg.nemochonk.as_ref().unwrap();
        let (dtype, e0) = qw
            .get_typed("model.layers.3.mlp.experts.0.up_proj.weight")
            .expect("expert tensor");
        println!("layer.3 experts.0.up: dtype={:?} len={}", dtype, e0.len());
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
        let sym_reg: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32 = sym2!(
            unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
            ["cuMemHostRegister_v2", "cuMemHostRegister"]
        );
        let sym_gdp: unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32 = sym2!(
            unsafe extern "C" fn(*mut u64, *mut std::ffi::c_void, u32) -> i32,
            ["cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer"]
        );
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
                    Tensor::borrow_raw_parts(
                        reg_buf as u64,
                        ctx.clone(),
                        vec![(blob_bytes / 4) as i32],
                        vec![1],
                    )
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
                    Tensor::borrow_raw_parts(
                        x_dev.cu_deviceptr(),
                        ctx.clone(),
                        vec![(2 * 768) as i32],
                        vec![1],
                    )
                });
                let ids_dev = cuda_core::DeviceBuffer::<i32>::from_host(&stream, &ids_t).unwrap();
                let ids_v: Arc<Tensor<i32>> = Arc::new(unsafe {
                    Tensor::borrow_raw_parts(ids_dev.cu_deviceptr(), ctx.clone(), vec![2], vec![1])
                });
                eprintln!("verify: launching");
                let out = gemm
                    .rows_gemm(&x_v, &w_view, &ids_v, 2, 4096, 768)
                    .expect("verify rows_gemm");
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
                println!(
                    "  worst got={:.6e} expect={:.6e}",
                    got[worst], expect[worst]
                );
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
                    let memcpy_dtoh: unsafe extern "C" fn(
                        *mut std::ffi::c_void,
                        u64,
                        usize,
                    ) -> i32 = sym2!(
                        unsafe extern "C" fn(*mut std::ffi::c_void, u64, usize) -> i32,
                        ["cuMemcpyDtoH_v2", "cuMemcpyDtoH"]
                    );
                    let mut dptr2 = 0u64;
                    let rc2 = unsafe { get_dev_ptr_of(&mut dptr2, reg_buf as *mut _) };
                    println!("  get_dev_ptr rc={rc2} dptr={dptr2:#x}");
                    let mut buf = vec![0u8; 64];
                    let rc3 = unsafe { memcpy_dtoh(buf.as_mut_ptr() as *mut _, dptr2, 64) };
                    let host_first: Vec<u8> = (0..64).map(|i| unsafe { *reg_buf.add(i) }).collect();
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
                Tensor::borrow_raw_parts(
                    reg_buf as u64,
                    ctx.clone(),
                    vec![(blob_bytes / 4) as i32],
                    vec![1],
                )
            });
            // up: R=10 N=4096 K=768 ; down: R=10 N=768 K=4096
            let mut xt = vec![0.0f32; 10 * 4096];
            for (i, v) in xt.iter_mut().enumerate() {
                *v = (i as f32 * 0.11).sin();
            }
            let ids_t: Vec<i32> = vec![0; 10];
            let x_dev = cuda_core::DeviceBuffer::<f32>::from_host(&stream, &xt).unwrap();
            let x_t: Arc<Tensor<f32>> = Arc::new(unsafe {
                Tensor::borrow_raw_parts(
                    x_dev.cu_deviceptr(),
                    ctx.clone(),
                    vec![(10 * 4096) as i32],
                    vec![1],
                )
            });
            let ids_dev = cuda_core::DeviceBuffer::<i32>::from_host(&stream, &ids_t).unwrap();
            let ids_v: Arc<Tensor<i32>> = Arc::new(unsafe {
                Tensor::borrow_raw_parts(ids_dev.cu_deviceptr(), ctx.clone(), vec![10], vec![1])
            });
            for (r, n, k, label) in [
                (10usize, 4096usize, 768usize, "up"),
                (10, 768, 4096, "down"),
            ] {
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
                let x_pool = cuda_core::DeviceBuffer::<f32>::from_host(&stream, &x_host).unwrap();
                let act_pool =
                    cuda_core::DeviceBuffer::<f32>::from_host(&stream, &vec![0.0f32; 10 * 4096])
                        .unwrap();
                let routed_pool =
                    cuda_core::DeviceBuffer::<f32>::from_host(&stream, &vec![0.0f32; 10 * 768])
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
                let ids_arc: Arc<Tensor<i32>> =
                    Arc::new(mk_view_i32(&ids_dev_for(&stream, &ids_host), &ctx));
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
                                std::slice::from_raw_parts(
                                    reg_buf.add((e * 4096 + n_i) * row_b),
                                    row_b,
                                )
                            };
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    rep.add((e * 4096 + n_i) * row_b),
                                    row_b,
                                )
                            };
                            for b in 0..24 {
                                dst[b * 16..b * 16 + 16]
                                    .copy_from_slice(&src[b * 17 + 1..b * 17 + 17]);
                                dst[data_b + b] = src[b * 17];
                            }
                        }
                    }
                    let flat: Arc<Tensor<u32>> = Arc::new(unsafe {
                        Tensor::borrow_raw_parts(
                            rep as u64,
                            ctx.clone(),
                            vec![(rep_bytes / 4) as i32],
                            vec![1],
                        )
                    });
                    let mut xt = vec![0.0f32; 2 * 768];
                    for k in 0..768 {
                        xt[k] = (k as f32 * 0.21).sin() * 0.5;
                        xt[768 + k] = (k as f32 * 0.13).cos();
                    }
                    let ids_t: Vec<i32> = vec![0, 1];
                    let x_dev = cuda_core::DeviceBuffer::<f32>::from_host(&stream, &xt).unwrap();
                    let x_v2: Arc<Tensor<f32>> = Arc::new(unsafe {
                        Tensor::borrow_raw_parts(
                            x_dev.cu_deviceptr(),
                            ctx.clone(),
                            vec![(2 * 768) as i32],
                            vec![1],
                        )
                    });
                    let ids_dev2 =
                        cuda_core::DeviceBuffer::<i32>::from_host(&stream, &ids_t).unwrap();
                    let ids_v2: Arc<Tensor<i32>> = Arc::new(unsafe {
                        Tensor::borrow_raw_parts(
                            ids_dev2.cu_deviceptr(),
                            ctx.clone(),
                            vec![2],
                            vec![1],
                        )
                    });
                    let out_pool =
                        cuda_core::DeviceBuffer::<f32>::from_host(&stream, &vec![0.0f32; 2 * 4096])
                            .unwrap();
                    let out_v2: Tensor<f32> = unsafe {
                        Tensor::borrow_raw_parts(
                            out_pool.cu_deviceptr(),
                            ctx.clone(),
                            vec![(2 * 4096) as i32],
                            vec![1],
                        )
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
                            let row =
                                unsafe { std::slice::from_raw_parts(rep.add(row_base), row_b) };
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
                                tempura_kernels::ggml::dequantize::dequantize_row_mxfp4(
                                    rb, &mut deq2,
                                );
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
                    println!(
                        "  worst got={:.6e} expect={:.6e}",
                        got2[worst2], expect2[worst2]
                    );
                    let a: Vec<String> = got2[..4].iter().map(|v| format!("{v:.6}")).collect();
                    let b: Vec<String> = expect2[..4].iter().map(|v| format!("{v:.6}")).collect();
                    println!(
                        "  got[0..4]=[{}] expect[0..4]=[{}]",
                        a.join(","),
                        b.join(",")
                    );
                }
            }
        }
    }
}

/// #50 rung 3 rung 1 — the GDP proj-GEMV probe (NEMO_PROBE_GDP=1).
///
/// The GDP sublayer's exit (<= ~20 ms/step from 90.6) is bounded below by
/// the projection weight read: 32 GDP layers x 61.6M params at Q8_0
/// density = ~2.09 GB/step. This probe measures the DSL kernel's
/// achievable GB/s at the two recorded decode shapes (the concat
/// q|k|v|z|beta|alpha GEMV and the o_proj), sweeping ROWS (rows per
/// program) x C (k-tile width) -- the discriminator's fatter-programs
/// discipline -- and gates numerics on sampled rows against the CPU f64
/// reference (the reassociation band, cancellation-aware).
fn gdp_probe(stream: &Arc<cuda_core::Stream>) {
    use tempura_kernels::cutile_deltanet::kernels as gdpk;
    use tempura_kernels::cutile_deltanet::{gdp_proj_gemm_ref, CutileGdp};

    let getenv_num = |k: &str, d: usize| -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(d)
    };
    let iters = getenv_num("NEMO_PROBE_GDP_ITERS", 30);
    let runs = getenv_num("NEMO_PROBE_GDP_RUNS", 3);
    let warmup = 3usize;
    let timing = || Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT);

    // ---- part 0: the load-path ceilings (the v1 [1]-op diagnosis) ----
    // ~61.6 MB per arm, P CTAs looping TILES [C]-tiles (pure streaming,
    // zero cross-thread ops in the loop; bcast/reduce arms add one op
    // per tile).
    {
        let p = 1158usize;
        macro_rules! time_ceiling {
            ($kern:ident, $src:expr, $tiles:expr, $c:expr, $total:expr, $label:expr) => {{
                let out_buf: Arc<Tensor<f32>> = cutile::api::zeros::<f32>(&[p])
                    .sync_on(stream)
                    .expect("out")
                    .into();
                let mk_view = || unsafe {
                    Tensor::<f32>::borrow_raw_parts(
                        out_buf.device_pointer().cu_deviceptr(),
                        out_buf.context().clone(),
                        vec![p as i32],
                        vec![1],
                    )
                };
                for _ in 0..warmup {
                    let r = unsafe {
                        gdpk::$kern(mk_view().partition([1]), $src.clone(), $tiles as i32)
                            .generics(vec![$c.to_string()])
                            .async_on(stream)
                            .expect("warmup")
                    };
                    drop(r);
                }
                let mut times = Vec::new();
                for _ in 0..runs {
                    let start = stream.record_event(timing()).expect("ev");
                    for _ in 0..iters {
                        let r = unsafe {
                            gdpk::$kern(mk_view().partition([1]), $src.clone(), $tiles as i32)
                                .generics(vec![$c.to_string()])
                                .async_on(stream)
                                .expect("launch")
                        };
                        drop(r);
                    }
                    let end = stream.record_event(timing()).expect("ev");
                    times.push(start.elapsed_ms(&end).expect("el") as f64 / iters as f64);
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let best = times[0];
                let gbps = $total as f64 / (best * 1e-3) / 1e9;
                println!(
                    "GDP|ceiling|{}|P={p} tiles={} C={}|best_ms={:.4}|GBps={:.1}",
                    $label, $tiles, $c, best, gbps
                );
            }};
        }
        let arm_bytes = |elem_bytes: usize, c: usize, tiles: usize| p * tiles * c * elem_bytes;
        let mut mk_buf = |n_bytes: usize| -> Vec<u8> {
            let mut buf = vec![0u8; n_bytes];
            let mut seed = 0xCE1C1u64;
            for b in buf.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 33) as u8;
            }
            buf
        };
        // f32 [128]
        {
            let (c, tiles) = (128usize, 104usize);
            let total = arm_bytes(4, c, tiles);
            let src: Arc<Tensor<f32>> = cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(
                mk_buf(total)
                    .chunks(4)
                    .map(|w| f32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
                    .collect::<Vec<f32>>(),
            ))
            .sync_on(stream)
            .expect("up")
            .into();
            time_ceiling!(gdp_stream_read_f32, src, tiles, c, total, "f32_C128");
        }
        // i8 [128]
        {
            let (c, tiles) = (128usize, 416usize);
            let total = arm_bytes(1, c, tiles);
            let src: Arc<Tensor<i8>> = cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(
                mk_buf(total)
                    .into_iter()
                    .map(|b| b as i8)
                    .collect::<Vec<i8>>(),
            ))
            .sync_on(stream)
            .expect("up")
            .into();
            time_ceiling!(gdp_stream_read_i8, src, tiles, c, total, "i8_C128");
        }
        // u32 [32]
        {
            let (c, tiles) = (32usize, 416usize);
            let total = arm_bytes(4, c, tiles);
            let src: Arc<Tensor<u32>> = cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(
                mk_buf(total)
                    .chunks(4)
                    .map(|w| u32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
                    .collect::<Vec<u32>>(),
            ))
            .sync_on(stream)
            .expect("up")
            .into();
            time_ceiling!(gdp_stream_read_u32, src, tiles, c, total, "u32_C32");
        }
        // u32 [32] WITHOUT convert_tile (integer acc)
        {
            let (c, tiles) = (32usize, 416usize);
            let total = arm_bytes(4, c, tiles);
            let src: Arc<Tensor<u32>> = cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(
                mk_buf(total)
                    .chunks(4)
                    .map(|w| u32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
                    .collect::<Vec<u32>>(),
            ))
            .sync_on(stream)
            .expect("up")
            .into();
            time_ceiling!(gdp_stream_read_u32_int, src, tiles, c, total, "u32_int_C32");
        }
        // u32 [128] WITHOUT convert_tile (wider tiles)
        {
            let (c, tiles) = (128usize, 104usize);
            let total = arm_bytes(4, c, tiles);
            let src: Arc<Tensor<u32>> = cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(
                mk_buf(total)
                    .chunks(4)
                    .map(|w| u32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
                    .collect::<Vec<u32>>(),
            ))
            .sync_on(stream)
            .expect("up")
            .into();
            time_ceiling!(
                gdp_stream_read_u32_int,
                src,
                tiles,
                c,
                total,
                "u32_int_C128"
            );
        }
        // f16 [128]: SKIPPED -- the f16 tile load is outside this DSL
        // build's grammar (the load_view_tko typeck rejection, same class
        // as the [1]-f16 scale load the v1 kernel hit).
        // bcast arm (f32 [128], +1 broadcast_scalar-add per tile)
        {
            let (c, tiles) = (128usize, 104usize);
            let total = arm_bytes(4, c, tiles);
            let src: Arc<Tensor<f32>> = cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(
                mk_buf(total)
                    .chunks(4)
                    .map(|w| f32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
                    .collect::<Vec<f32>>(),
            ))
            .sync_on(stream)
            .expect("up")
            .into();
            time_ceiling!(
                gdp_stream_read_bcast,
                src,
                tiles,
                c,
                total,
                "bcast_f32_C128"
            );
        }
        // reduce arm (f32 [128], +1 reduce_sum per tile)
        {
            let (c, tiles) = (128usize, 104usize);
            let total = arm_bytes(4, c, tiles);
            let src: Arc<Tensor<f32>> = cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(
                mk_buf(total)
                    .chunks(4)
                    .map(|w| f32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
                    .collect::<Vec<f32>>(),
            ))
            .sync_on(stream)
            .expect("up")
            .into();
            time_ceiling!(
                gdp_stream_read_reduce,
                src,
                tiles,
                c,
                total,
                "reduce_f32_C128"
            );
        }
    }

    // ---- part 0b: the in-tree kpar8_db Q6K GEMV at the concat shape ----
    {
        let n = 18528usize;
        let kb = 24usize; // 24 blocks x 256 elems = the recorded rung-6 shape
                          // (2x the engine's real concat blob: k=3072 -> kb=12;
                          // the old "/ 128" note was the rung-6 OOB's origin)
        let q6k = tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv::try_load(stream.clone());
        match q6k {
            Some(q6k) => {
                let mut seed = 0x9696u64;
                let packed: Vec<u32> = (0..n * kb * 53)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (seed >> 32) as u32
                    })
                    .collect();
                let packed_t: Arc<Tensor<u32>> =
                    cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(packed))
                        .sync_on(stream)
                        .expect("packed up")
                        .into();
                let x: Vec<f32> = {
                    // kb*256 elements (the kpar8_db contract x.len() >=
                    // k_blocks*256): ramp over the engine's real k=3072,
                    // zero-pad the tail. The historical 3072-element x
                    // against kb=24 was the rung-6 OOB (issue #50).
                    let mut v = vec![0.0f32; kb * 256];
                    for (i, e) in v.iter_mut().take(3072).enumerate() {
                        *e = i as f32 * 1e-3;
                    }
                    v
                };
                let x_t: Arc<Tensor<f32>> =
                    cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(x))
                        .sync_on(stream)
                        .expect("x up")
                        .into();
                for _ in 0..warmup {
                    let _ = q6k.forward_ptx_db_d2d(&x_t, &packed_t, n, kb);
                }
                let bytes = (n * kb * 53 * 4 + kb * 256 * 4) as f64;
                let mut times = Vec::new();
                for _ in 0..runs {
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        let _ = q6k.forward_ptx_db_d2d(&x_t, &packed_t, n, kb);
                    }
                    times.push(t0.elapsed().as_secs_f64() * 1e3 / iters as f64);
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let best = times[0];
                let gbps = bytes / (best * 1e-3) / 1e9;
                println!(
                    "GDP|kpar8_db_q6k|n={n}|kb={kb}|best_ms={best:.4}|GBps={gbps:.1}|incl_alloc_sync_overhead=true"
                );
            }
            None => println!("GDP|kpar8_db_q6k|NOT-LOADED"),
        }
    }

    let rows_sweep: Vec<usize> = std::env::var("NEMO_PROBE_GDP_ROWS")
        .unwrap_or_else(|_| "4,8,16,32".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let c_sweep: Vec<usize> = std::env::var("NEMO_PROBE_GDP_C")
        .unwrap_or_else(|_| "32,128".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    let mut gd = CutileGdp::new();
    // (label, n, k, kb) at the recorded rung-3 decode shapes; the concat
    // n=18528 = 3072 q + 9216 k + 4608 v + 1536 z + 72 beta + 24 alpha.
    let shapes: &[(&str, usize, usize, usize, usize)] = &[
        ("concat", 18528, 3072, 96, 32),
        ("o_proj", 3072, 1536, 48, 32),
    ];

    for &(label, n, k, kb, layers) in shapes {
        // synthetic repacked blob: random s8 data + f16-representable
        // scales (any s8 is valid Q8_0 payload)
        let mut seed = 0x64D064D0u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as i32
        };
        let data: Vec<i8> = (0..n * kb * 32)
            .map(|_| (rnd() % 256 - 128) as i8)
            .collect();
        let scales: Vec<f32> = (0..n * kb)
            .map(|_| {
                let e = rnd() % 12 - 6;
                let m = 1 + (rnd() % 16);
                (m as f32 / 16.0) * (2.0f32).powi(e)
            })
            .chain(std::iter::repeat(0.0).take(4))
            .collect();
        let x: Vec<f32> = (0..k).map(|_| rnd() as f32 / 1e6).collect();

        let data_t: Arc<Tensor<i8>> =
            cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(data.clone()))
                .sync_on(stream)
                .expect("data upload")
                .into();
        let scales_t: Arc<Tensor<f32>> =
            cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(scales.clone()))
                .sync_on(stream)
                .expect("scales upload")
                .into();
        let x_t: Arc<Tensor<f32>> =
            cutile::api::copy_host_vec_to_device(&std::sync::Arc::new(x.clone()))
                .sync_on(stream)
                .expect("x upload")
                .into();

        let bytes = n * kb * 32 + n * kb * 4 + k * 4;
        for &rows in &rows_sweep {
            if n % rows != 0 {
                continue;
            }
            for &c in &c_sweep {
                if c > 128 || kb % (c / 32) != 0 {
                    continue;
                }
                // warmup (JIT on first call)
                for _ in 0..warmup {
                    let out_view = gd.proj_out_view(stream, n).expect("out buf");
                    gd.proj_gemm(stream, out_view, &x_t, &data_t, &scales_t, n, kb, rows, c)
                        .expect("warmup launch");
                }
                let mut times = Vec::new();
                for _ in 0..runs {
                    let start = stream.record_event(timing()).expect("event");
                    for _ in 0..iters {
                        let out_view = gd.proj_out_view(stream, n).expect("out buf");
                        gd.proj_gemm(stream, out_view, &x_t, &data_t, &scales_t, n, kb, rows, c)
                            .expect("launch");
                    }
                    let end = stream.record_event(timing()).expect("event");
                    times.push(start.elapsed_ms(&end).expect("elapsed") as f64 / iters as f64);
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let best = times[0];
                let gbps = bytes as f64 / (best * 1e-3) / 1e9;
                let per_step_ms = best * layers as f64;
                println!(
                    "GDP|{label}|n={n}|k={k}|rows={rows}|C={c}|best_ms={best:.4}|GBps={gbps:.1}|x{layers}_layers={per_step_ms:.2}ms/step"
                );

                // numerics on sampled rows (every swept combo -- cheap)
                let owner = gd.take_proj_out().unwrap();
                let got = owner.to_host_vec().sync_on(stream).expect("out download");
                let mut checked = 0usize;
                let mut worst_rel = 0.0f64;
                for row in (0..n).step_by((n / 32).max(1)) {
                    let want = gdp_proj_gemm_ref(&x, &data, &scales, row, k);
                    let terms: f64 = (0..k)
                        .map(|i| {
                            let d = scales[row * kb + i / 32] as f64;
                            (data[row * kb * 32 + i] as f64) * d * x[i] as f64
                        })
                        .map(|t| t.abs())
                        .sum();
                    let diff = (got[row] as f64 - want).abs();
                    let got_row = got[row];
                    let rel = if terms > 0.0 { diff / terms } else { diff };
                    worst_rel = worst_rel.max(rel);
                    assert!(
                        diff <= 1e-4 * terms + 1e-6,
                        "GDP numerics row={row} gpu={got_row} cpu={want} diff={diff}"
                    );
                    checked += 1;
                }
                println!("GDP|{label}|rows={rows}|C={c}|checked={checked} rows|worst_rel={worst_rel:.2e}|PASS");
            }
        }
    }
}

/// #50 rung 3 — the L2-hot mma_grouped discriminator (NEMO_PROBE_BW=1).
///
/// The rung-2 baseline measured the engine's expert reads at 10.6 GB/s
/// (mma tier, 16.7 MB/launch) and left the attribution open: is the wall
/// the DEVICEMAP read path itself or the mma kernel's read machinery?
/// This ladder runs the SAME kernel at the recorded decode shapes
/// (up: N=4096 K=768 KB=24, down: N=768 K=4096 KB=128, G=10 groups of
/// one slot, g16=160) against two expert-weight layouts:
///   reg — anon mmap + cuMemHostRegister(DEVICEMAP), register first,
///         write second (the engine's staging-copy path verbatim),
///   dev — cudaMalloc'd (DeviceBuffer), the same bytes;
/// each cold (fresh experts every launch; the ids sequence wraps only
/// after a full pool, keeping the reuse distance ~pool size >> L2) and
/// L2-hot (ids cycling within 3 experts ~= the M1-era hot buffer).
/// Per-launch device time via timing events; a read-dominated ceiling
/// arm re-uses quantize_rows as an elementwise reader over each layout.
/// A 2-expert sanity block gates every (shape, layout) against the CPU
/// dequant reference so a view-arithmetic bug cannot produce plausible
/// timings on garbage (fail closed).
fn bw_ladder(
    gemm: &CutileMxfp4Gemm,
    stream: &Arc<cuda_core::Stream>,
    ctx: &Arc<cuda_core::Context>,
) {
    use cuda_core::{f4e2m1fnx2, f8e8m0fnu, DeviceBuffer};
    use tempura_kernels::ggml::{blocks::BlockMxfp4, dequantize::dequantize_row_mxfp4};

    let getenv_num = |k: &str, d: usize| -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(d)
    };
    let iters = getenv_num("NEMO_PROBE_BW_ITERS", 20);
    let runs = getenv_num("NEMO_PROBE_BW_RUNS", 3);
    let e_pool = getenv_num("NEMO_PROBE_BW_EPOOL", 256);
    let g = getenv_num("NEMO_PROBE_BW_G", 10); // top-10 distinct experts per token at decode m=1
    let g16 = g * 16;
    let warmup = 3usize;
    // the FAT-kernel BN sweep (rung 2): "none" skips the fat arms entirely
    let fat_bns: Vec<usize> = std::env::var("NEMO_PROBE_BW_FAT")
        .unwrap_or_else(|_| "16,32,64,128".into())
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&bn| bn >= 8 && bn <= 128)
        .collect();

    // L0: the sm_121 memory-system facts (dlsym; stable CUdevice_attribute values)
    let getattr: unsafe extern "C" fn(*mut i32, i32, i32) -> i32 = sym2!(
        unsafe extern "C" fn(*mut i32, i32, i32) -> i32,
        ["cuDeviceGetAttribute"]
    );
    let attr = |id: i32| -> i64 {
        let mut v = 0i32;
        unsafe { getattr(&mut v as *mut i32, id, 0) };
        v as i64
    };
    println!(
        "BWLADDER|attrs|sm_count={}|l2_bytes={}|max_thr_per_sm={}|mem_clock_kHz={}|core_clock_kHz={}|bus_width_b={}|pageable_access={}|uva={}",
        attr(16), attr(38), attr(39), attr(36), attr(13), attr(90), attr(21), attr(37)
    );
    let l2_bytes = attr(38) as usize;

    let sym_reg: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32 = sym2!(
        unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
        ["cuMemHostRegister_v2", "cuMemHostRegister"]
    );
    let timing = || Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT);

    // (label, n, k, kb) at the recorded rung-2 decode shapes
    let shapes: &[(&str, usize, usize, usize)] = &[("up", 4096, 768, 24), ("down", 768, 4096, 128)];
    let want: Vec<String> = std::env::var("NEMO_PROBE_BW_SHAPES")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    for &(label, n, k, kb) in shapes {
        if !want.is_empty() && !want.iter().any(|s| s == label) {
            continue;
        }
        let row_bytes = kb * 17;
        let per_expert = n * row_bytes;
        let pool_bytes = e_pool * per_expert;
        let bytes_per_launch = g * per_expert;

        // -- synthetic repacked pool (random bytes; the UE8M0 scale bytes
        //    clamped <= 200 so the mma output stays finite) -------------
        let mut pool = vec![0u8; pool_bytes];
        let mut seed = 0xBEEF_C0DEu64;
        for b in pool.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 33) as u8;
        }
        for e in 0..e_pool {
            for r in 0..n {
                let row = (e * n + r) * row_bytes;
                for s in 0..kb {
                    pool[row + kb * 16 + s] %= 201;
                }
            }
        }
        // NEMO_PROBE_BW_SCPAIR=1: force each row's scale PAIRS equal (the
        // two k32 halves of every k64 tile share one scale) -- if the
        // fat BN>=32 A/B failure vanishes, the backend's wide path
        // swaps/misassigns the per-half scale bytes; if it persists, the
        // failure is elsewhere
        if std::env::var("NEMO_PROBE_BW_SCPAIR").as_deref() == Ok("1") {
            for e in 0..e_pool {
                for r in 0..n {
                    let row = (e * n + r) * row_bytes;
                    let mut s = 0;
                    while s < kb {
                        pool[row + kb * 16 + s + 1] = pool[row + kb * 16 + s];
                        s += 2;
                    }
                }
            }
        }
        // NEMO_PROBE_BW_SCMIN: lift the synthetic scale bytes off the
        // UE8M0 denormal floor (real convert output lives near e=128;
        // the A/B at scmin=127 isolates the denormal-handling class)
        let scmin: u8 = std::env::var("NEMO_PROBE_BW_SCMIN")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0);
        if scmin > 0 {
            for e in 0..e_pool {
                for r in 0..n {
                    let row = (e * n + r) * row_bytes;
                    for s in 0..kb {
                        let v = pool[row + kb * 16 + s];
                        if v < scmin {
                            pool[row + kb * 16 + s] = v % (201 - scmin as usize) as u8 + scmin;
                        }
                    }
                }
            }
        }

        // -- layout reg: anon mmap + DEVICEMAP (register FIRST, write
        //    SECOND; base rounded into 64-KB alignment — the M1 finding:
        //    cuMemHostRegister needs the SYSTEM page size) --------------
        let reg_len = pool_bytes.div_ceil(65536) * 65536;
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reg_len + 131072,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                -1,
                0,
            )
        };
        assert!(raw != libc::MAP_FAILED, "bw: anon mmap failed");
        let base = ((raw as usize) + 65535) & !65535;
        let rc = unsafe { sym_reg(base as *mut std::ffi::c_void, reg_len, 0x2) };
        println!(
            "BWLADDER|{label}|register|rc={rc}|base={base:#x}|len={reg_len}|pool={pool_bytes}"
        );
        if rc != 0 {
            panic!("bw: cuMemHostRegister rc={rc} (fail closed)");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(pool.as_ptr(), base as *const u8 as *mut u8, pool_bytes);
        }

        // -- layout dev: cudaMalloc'd, the same bytes --------------------
        let dev = DeviceBuffer::<u8>::from_host(stream, &pool).expect("bw: dev pool alloc");
        stream.synchronize().expect("sync");

        // -- strided operand views per layout (the engine's blob views:
        //    data [E*N, KB*16] / scales [E*N, KB], row stride KB*17) ----
        let mk_views = |p: u64,
                        ctx: &Arc<cuda_core::Context>|
         -> (Arc<Tensor<f4e2m1fnx2>>, Arc<Tensor<f8e8m0fnu>>) {
            let data = unsafe {
                Tensor::<f4e2m1fnx2>::borrow_raw_parts(
                    p,
                    ctx.clone(),
                    vec![(e_pool * n) as i32, (kb * 16) as i32],
                    vec![row_bytes as i32, 1],
                )
            };
            let scales = unsafe {
                Tensor::<f8e8m0fnu>::borrow_raw_parts(
                    p + (kb * 16) as u64,
                    ctx.clone(),
                    vec![(e_pool * n) as i32, kb as i32],
                    vec![row_bytes as i32, 1],
                )
            };
            (Arc::new(data), Arc::new(scales))
        };
        let (reg_data, reg_scales) = mk_views(base as u64, ctx);
        let (dev_data, dev_scales) = mk_views(dev.cu_deviceptr(), ctx);

        // -- layout comp: a FRESH anon mmap -> ibv reg_mr (tp-ring
        //    uverbs) -> cuMemHostRegister(DEVICEMAP) — the round-32/33
        //    composite, the TP expert-home class (fabric-reachable AND
        //    SM-readable). ORDER MATTERS: reg_mr BEFORE the CUDA
        //    registration (CUDA-first breaks reg_mr, EFAULT); the bytes
        //    land SECOND. The uverbs context is HELD for the pool's
        //    lifetime (dropping it tears the MR down). Fail-closed:
        //    registration failure aborts, never silently skips the arm.
        #[cfg(feature = "uverbs")]
        let (comp_base, comp_views, _comp_uv): (
            Option<usize>,
            Option<(Arc<Tensor<f4e2m1fnx2>>, Arc<Tensor<f8e8m0fnu>>)>,
            Option<tp_ring::uverbs::UvContext>,
        ) = {
            let devname = std::env::var("NEMO_PROBE_UVDEV").unwrap_or_else(|_| "mlx5_0".into());
            match tp_ring::uverbs::UvContext::open(&devname) {
                Ok(uv) => {
                    let raw2 = unsafe {
                        libc::mmap(
                            std::ptr::null_mut(),
                            reg_len + 131072,
                            libc::PROT_READ | libc::PROT_WRITE,
                            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                            -1,
                            0,
                        )
                    };
                    assert!(raw2 != libc::MAP_FAILED, "bw: composite mmap failed");
                    let base2 = ((raw2 as usize) + 65535) & !65535;
                    uv.reg_mr(
                        base2 as *mut u8,
                        reg_len,
                        tp_ring::uverbs::ACCESS_LOCAL_WRITE,
                    )
                    .expect("bw: composite reg_mr (fail closed)");
                    let rc = unsafe { sym_reg(base2 as *mut std::ffi::c_void, reg_len, 0x2) };
                    assert_eq!(
                        rc, 0,
                        "bw: composite cuMemHostRegister rc={rc} (fail closed)"
                    );
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            pool.as_ptr(),
                            base2 as *const u8 as *mut u8,
                            pool_bytes,
                        );
                    }
                    println!(
                        "BWLADDER|{label}|composite|reg_mr+DEVICEMAP|base={base2:#x}|len={reg_len}|pool={pool_bytes}"
                    );
                    let v = mk_views(base2 as u64, ctx);
                    (Some(base2), Some(v), Some(uv))
                }
                Err(e) => {
                    println!("BWLADDER|{label}|composite|UNAVAILABLE|{e}");
                    (None, None, None)
                }
            }
        };
        #[cfg(not(feature = "uverbs"))]
        let (comp_base, comp_views): (
            Option<usize>,
            Option<(Arc<Tensor<f4e2m1fnx2>>, Arc<Tensor<f8e8m0fnu>>)>,
        ) = (None, None);

        // -- activations: 160 rows, valid at group-first rows 0,16,..,144 -
        let mut xh = vec![0.0f32; g16 * k];
        for gi in 0..g {
            for kk in 0..k {
                xh[gi * 16 * k + kk] = ((gi as f32 * 7.3 + kk as f32 * 0.11).sin()) * 0.9;
            }
        }
        let x_dev = DeviceBuffer::<f32>::from_host(stream, &xh).expect("bw: x alloc");
        let packed_dev =
            DeviceBuffer::<u8>::from_host(stream, &vec![0u8; g16 * k / 2]).expect("bw: p alloc");
        let xs_dev =
            DeviceBuffer::<u8>::from_host(stream, &vec![0u8; g16 * k / 32]).expect("bw: s alloc");
        let flat_u8 = |b: &DeviceBuffer<u8>, len: usize| -> Tensor<u8> {
            unsafe {
                Tensor::borrow_raw_parts(b.cu_deviceptr(), ctx.clone(), vec![len as i32], vec![1])
            }
        };
        let x_v = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                x_dev.cu_deviceptr(),
                ctx.clone(),
                vec![(g16 * k) as i32],
                vec![1],
            )
        };
        gemm.quantize_rows(
            &x_v,
            &flat_u8(&packed_dev, g16 * k / 2),
            &flat_u8(&xs_dev, g16 * k / 32),
            g16,
            k,
        )
        .expect("bw: quantize");
        let typed = |b: &DeviceBuffer<u8>, rows: usize, cols: usize| -> Arc<Tensor<f4e2m1fnx2>> {
            Arc::new(unsafe {
                Tensor::<f4e2m1fnx2>::borrow_raw_parts(
                    b.cu_deviceptr(),
                    ctx.clone(),
                    vec![rows as i32, cols as i32],
                    vec![cols as i32, 1],
                )
            })
        };
        let typed_s = |b: &DeviceBuffer<u8>, rows: usize, cols: usize| -> Arc<Tensor<f8e8m0fnu>> {
            Arc::new(unsafe {
                Tensor::<f8e8m0fnu>::borrow_raw_parts(
                    b.cu_deviceptr(),
                    ctx.clone(),
                    vec![rows as i32, cols as i32],
                    vec![cols as i32, 1],
                )
            })
        };
        let lhs_packed = typed(&packed_dev, g16, k / 2);
        let lhs_scales = typed_s(&xs_dev, g16, k / 32);
        let out_dev =
            DeviceBuffer::<f32>::from_host(stream, &vec![0.0f32; g16 * n]).expect("bw: out alloc");
        let out_v = unsafe {
            Tensor::<f32>::borrow_raw_parts(
                out_dev.cu_deviceptr(),
                ctx.clone(),
                vec![(g16 * n) as i32],
                vec![1],
            )
        };

        // -- sanity: 2-expert mma vs the CPU dequant reference, both
        //    layouts (gate 1.0 in cancellation-aware form; the act-quant
        //    class is ~1e-2, garbage is >> 1) -----------------------------
        {
            let ids2 = [7i32, 123i32];
            let mut x2h = vec![0.0f32; 32 * k];
            for gi in 0..2 {
                let e = ids2[gi] as usize;
                for kk in 0..k {
                    x2h[gi * 16 * k + kk] = ((e as f32 * 3.7 + kk as f32 * 0.13).sin()) * 0.7;
                }
            }
            let x2 = DeviceBuffer::<f32>::from_host(stream, &x2h).expect("x2 alloc");
            let p2 =
                DeviceBuffer::<u8>::from_host(stream, &vec![0u8; 32 * k / 2]).expect("p2 alloc");
            let s2 =
                DeviceBuffer::<u8>::from_host(stream, &vec![0u8; 32 * k / 32]).expect("s2 alloc");
            let x2_v = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    x2.cu_deviceptr(),
                    ctx.clone(),
                    vec![(32 * k) as i32],
                    vec![1],
                )
            };
            gemm.quantize_rows(
                &x2_v,
                &flat_u8(&p2, 32 * k / 2),
                &flat_u8(&s2, 32 * k / 32),
                32,
                k,
            )
            .expect("quantize2");
            let lp2 = typed(&p2, 32, k / 2);
            let ls2 = typed_s(&s2, 32, k / 32);
            let ids2d = DeviceBuffer::<i32>::from_host(stream, &ids2).expect("ids2 alloc");
            let ids2a = Arc::new(unsafe {
                Tensor::<i32>::borrow_raw_parts(ids2d.cu_deviceptr(), ctx.clone(), vec![2], vec![1])
            });
            let out2 =
                DeviceBuffer::<f32>::from_host(stream, &vec![0.0f32; 32 * n]).expect("out2 alloc");
            let out2_v = Arc::new(unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    out2.cu_deviceptr(),
                    ctx.clone(),
                    vec![(32 * n) as i32],
                    vec![1],
                )
            });
            let mut sanity_arms: Vec<(&str, Arc<Tensor<f4e2m1fnx2>>, Arc<Tensor<f8e8m0fnu>>)> = vec![
                ("reg", reg_data.clone(), reg_scales.clone()),
                ("dev", dev_data.clone(), dev_scales.clone()),
            ];
            if let Some((d, s)) = &comp_views {
                sanity_arms.push(("comp", d.clone(), s.clone()));
            }
            for (tag, data, scales) in sanity_arms {
                gemm.mma_grouped(&out2_v, &lp2, &ls2, &data, &scales, &ids2a, 32, n, kb)
                    .expect("sanity mma");
                stream.synchronize().expect("sync");
                let got = out2_v.clone().to_host_vec().sync_on(stream).expect("d2h");
                let mut deq = vec![0.0f32; 32];
                let mut worst = 0.0f64;
                let mut nan = false;
                for gi in 0..2 {
                    let e = ids2[gi] as usize;
                    let xr = &x2h[gi * 16 * k..gi * 16 * k + k];
                    for nn in 0..n {
                        let row = (e * n + nn) * row_bytes;
                        let mut acc = 0.0f64;
                        let mut abs_acc = 0.0f64;
                        for b in 0..kb {
                            let mut blk = [0u8; 17];
                            blk[0] = pool[row + kb * 16 + b];
                            blk[1..17].copy_from_slice(&pool[row + b * 16..row + b * 16 + 16]);
                            let rb: &[BlockMxfp4] = unsafe {
                                std::slice::from_raw_parts(
                                    &blk as *const u8 as *const BlockMxfp4,
                                    1,
                                )
                            };
                            dequantize_row_mxfp4(rb, &mut deq);
                            for kk in 0..32 {
                                let term = deq[kk] as f64 * xr[b * 32 + kk] as f64;
                                acc += term;
                                abs_acc += term.abs();
                            }
                        }
                        let gv = got[gi * 16 * n + nn] as f64;
                        if !gv.is_finite() {
                            nan = true;
                        }
                        let rel = (gv - acc).abs() / (abs_acc * 0.1 + 1e-3);
                        worst = worst.max(rel);
                    }
                }
                println!("BWLADDER|{label}|{tag}|sanity|worst_rel={worst:.3e}|nan={nan}|gate=1.0");
                if nan || !(worst.is_finite()) || worst > 1.0 {
                    println!("FAIL: bw sanity gate ({label}/{tag}) — timings on garbage are void");
                    std::process::exit(1);
                }
                // -- the FAT-kernel CPU-reference gate (external truth,
                //    cancellation-aware -- the same gate the 8-wide
                //    sanity runs; the A/B above only compares against
                //    the 8-wide kernel, this anchors to the ggml
                //    dequant reference) ---------------------------------
                for bn in fat_bns.iter() {
                    if n % bn != 0 {
                        continue;
                    }
                    let outf = DeviceBuffer::<f32>::from_host(stream, &vec![0.0f32; 32 * n])
                        .expect("outf alloc");
                    let outf_v = Arc::new(unsafe {
                        Tensor::<f32>::borrow_raw_parts(
                            outf.cu_deviceptr(),
                            ctx.clone(),
                            vec![(32 * n) as i32],
                            vec![1],
                        )
                    });
                    gemm.mma_grouped_fat(
                        &outf_v, &lp2, &ls2, &data, &scales, &ids2a, 32, n, kb, *bn,
                    )
                    .expect("sanity mma fat");
                    stream.synchronize().expect("sync");
                    let got = outf_v.clone().to_host_vec().sync_on(stream).expect("d2h");
                    let got8 = out2_v.clone().to_host_vec().sync_on(stream).expect("d2h8");
                    let mut deq = vec![0.0f32; 32];
                    let mut worst = 0.0f64;
                    let mut nan = false;
                    // the A/B class band: |fat - 8wide| / abs_acc (the
                    // cancellation-aware form -- a naive rel-to-result
                    // false-alarms on crushed synthetic sums, the q6k
                    // probe lesson; the band measures reassociation
                    // distance in units of the sum's own magnitude)
                    let mut ab_mism = 0u64;
                    let mut ab_worst = 0.0f64;
                    for gi in 0..2 {
                        let e = ids2[gi] as usize;
                        let xr = &x2h[gi * 16 * k..gi * 16 * k + k];
                        for nn in 0..n {
                            let row = (e * n + nn) * row_bytes;
                            let mut acc = 0.0f64;
                            let mut abs_acc = 0.0f64;
                            for b in 0..kb {
                                let mut blk = [0u8; 17];
                                blk[0] = pool[row + kb * 16 + b];
                                blk[1..17].copy_from_slice(&pool[row + b * 16..row + b * 16 + 16]);
                                let rb: &[BlockMxfp4] = unsafe {
                                    std::slice::from_raw_parts(
                                        &blk as *const u8 as *const BlockMxfp4,
                                        1,
                                    )
                                };
                                dequantize_row_mxfp4(rb, &mut deq);
                                for kk in 0..32 {
                                    let term = deq[kk] as f64 * xr[b * 32 + kk] as f64;
                                    acc += term;
                                    abs_acc += term.abs();
                                }
                            }
                            let gv = got[gi * 16 * n + nn] as f64;
                            if !gv.is_finite() {
                                nan = true;
                            }
                            let rel = (gv - acc).abs() / (abs_acc * 0.1 + 1e-3);
                            worst = worst.max(rel);
                            let idx = gi * 16 * n + nn;
                            if got[idx].to_bits() != got8[idx].to_bits() {
                                ab_mism += 1;
                                ab_worst = ab_worst
                                    .max((got[idx] - got8[idx]).abs() as f64 / (abs_acc + 1e-9));
                            }
                        }
                    }
                    println!(
                        "BWLADDER|{label}|{tag}|fat_gate|bn={bn}|cpu_worst_rel={worst:.3e}|ab_mismatch={ab_mism}|ab_band={ab_worst:.3e}|nan={nan}",
                    );
                    let class_gate: f64 = std::env::var("NEMO_PROBE_BW_AB_BAND")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(1.0e-5);
                    if nan || !(worst.is_finite()) || worst > 1.0 {
                        println!(
                            "FAIL: fat CPU-reference gate ({label}/{tag}/bn={bn}) — external truth, fail closed"
                        );
                        std::process::exit(1);
                    }
                    // strictness: bn=16 MUST be bit-identical (0 mismatches,
                    // constructional neutrality); bn>=32 is the backend's
                    // wide-tiling class -- gated at the measured
                    // cancellation-aware band, ppl-arbitrated
                    if ab_mism != 0 && (*bn == 16 || ab_worst > class_gate) {
                        println!(
                            "FAIL: fat A/B band ({label}/{tag}/bn={bn}) — ab_band={ab_worst:.3e} > {class_gate:.1e} (or bn=16 not bit-neutral)"
                        );
                        std::process::exit(1);
                    }
                }
                // (the earlier standalone bitwise A/B block was superseded
                // by the fat_gate loop above -- the naive rel-to-result
                // metric it used false-alarms on cancellative sums)
            }
        }

        // -- ids tables: cold rotates the pool (reuse distance = pool
        //    size >> L2); hot cycles 3 experts (the M1-era hot buffer) --
        let n_cold = runs * (warmup + iters);
        let cold_ids: Vec<i32> = (0..n_cold * g)
            .map(|i| ((i * 7 + 3) % e_pool) as i32)
            .collect();
        let cold_dev = DeviceBuffer::<i32>::from_host(stream, &cold_ids).expect("cold ids alloc");
        let hot_ids: Vec<i32> = (0..g).map(|j| ((j % 10) / 4) as i32).collect();
        let hot_dev = DeviceBuffer::<i32>::from_host(stream, &hot_ids).expect("hot ids alloc");
        stream.synchronize().expect("sync");

        let ids_view = |b: &DeviceBuffer<i32>, idx: usize| -> Arc<Tensor<i32>> {
            Arc::new(unsafe {
                Tensor::<i32>::borrow_raw_parts(
                    b.cu_deviceptr() + (idx as u64) * 4,
                    ctx.clone(),
                    vec![g as i32],
                    vec![1],
                )
            })
        };

        // -- the arms ------------------------------------------------------
        let bw_report = |temp: &str, tag: &str, run: usize, times: &[f32]| {
            let mut s: Vec<f32> = times.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = s.iter().sum::<f32>() / s.len() as f32;
            let gbps = bytes_per_launch as f64 / (mean as f64 * 1e-3) / 1e9;
            println!(
                "BWLADDER|{label}|{tag}|{temp}|run{run}|mean_ms={mean:.4}|min_ms={:.4}|med_ms={:.4}|max_ms={:.4}|gbps={gbps:.2}|bytes={bytes_per_launch}",
                s[0], s[s.len() / 2], *s.last().unwrap()
            );
        };

        let launch = |data: &Arc<Tensor<f4e2m1fnx2>>,
                      scales: &Arc<Tensor<f8e8m0fnu>>,
                      ids: &Arc<Tensor<i32>>| {
            gemm.mma_grouped_async(
                &out_v,
                &lhs_packed,
                &lhs_scales,
                data,
                scales,
                ids,
                g16,
                n,
                kb,
            )
            .expect("bw mma");
        };

        let mut timing_arms: Vec<(&str, &Arc<Tensor<f4e2m1fnx2>>, &Arc<Tensor<f8e8m0fnu>>)> = vec![
            ("reg", &reg_data, &reg_scales),
            ("dev", &dev_data, &dev_scales),
        ];
        if let Some((d, s)) = &comp_views {
            timing_arms.push(("comp", d, s));
        }

        for run in 0..runs {
            let base_idx = run * (warmup + iters);
            for &(tag, data, scales) in &timing_arms {
                // cold: fresh experts every launch (ids rotate through the pool)
                for j in 0..warmup {
                    launch(data, scales, &ids_view(&cold_dev, (base_idx + j) * g));
                }
                stream.synchronize().expect("sync");
                let mut t = Vec::with_capacity(iters);
                for j in 0..iters {
                    let ids = ids_view(&cold_dev, (base_idx + warmup + j) * g);
                    let start = stream.record_event(timing()).expect("event");
                    launch(data, scales, &ids);
                    let end = stream.record_event(timing()).expect("event");
                    t.push(start.elapsed_ms(&end).expect("elapsed"));
                }
                bw_report("cold", tag, run, &t);

                // hot: the same 3 experts every launch (~5 MB unique, << L2)
                for _ in 0..warmup {
                    launch(data, scales, &ids_view(&hot_dev, 0));
                }
                stream.synchronize().expect("sync");
                let mut t = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let ids = ids_view(&hot_dev, 0);
                    let start = stream.record_event(timing()).expect("event");
                    launch(data, scales, &ids);
                    let end = stream.record_event(timing()).expect("event");
                    t.push(start.elapsed_ms(&end).expect("elapsed"));
                }
                bw_report("hot", tag, run, &t);

                // -- the FAT-kernel arms (rung 2 restructure): same cold/
                //    hot protocol per BN in the sweep ---------------------
                for bn in fat_bns.iter() {
                    if n % bn != 0 {
                        continue;
                    }
                    let launch_fat = |data: &Arc<Tensor<f4e2m1fnx2>>,
                                      scales: &Arc<Tensor<f8e8m0fnu>>,
                                      ids: &Arc<Tensor<i32>>| {
                        gemm.mma_grouped_fat_async(
                            &out_v,
                            &lhs_packed,
                            &lhs_scales,
                            data,
                            scales,
                            ids,
                            g16,
                            n,
                            kb,
                            *bn,
                        )
                        .expect("bw mma fat");
                    };
                    // cold: fresh experts every launch (ids rotate the pool)
                    for j in 0..warmup {
                        launch_fat(data, scales, &ids_view(&cold_dev, (base_idx + j) * g));
                    }
                    stream.synchronize().expect("sync");
                    let mut t = Vec::with_capacity(iters);
                    for j in 0..iters {
                        let ids = ids_view(&cold_dev, (base_idx + warmup + j) * g);
                        let start = stream.record_event(timing()).expect("event");
                        launch_fat(data, scales, &ids);
                        let end = stream.record_event(timing()).expect("event");
                        t.push(start.elapsed_ms(&end).expect("elapsed"));
                    }
                    bw_report("cold", &format!("{tag}_fat{bn}"), run, &t);

                    // hot: the same 3 experts every launch
                    for _ in 0..warmup {
                        launch_fat(data, scales, &ids_view(&hot_dev, 0));
                    }
                    stream.synchronize().expect("sync");
                    let mut t = Vec::with_capacity(iters);
                    for _ in 0..iters {
                        let ids = ids_view(&hot_dev, 0);
                        let start = stream.record_event(timing()).expect("event");
                        launch_fat(data, scales, &ids);
                        let end = stream.record_event(timing()).expect("event");
                        t.push(start.elapsed_ms(&end).expect("elapsed"));
                    }
                    bw_report("hot", &format!("{tag}_fat{bn}"), run, &t);
                }
            }
        }

        // -- the read-path ceiling: quantize_rows as a read-dominated
        //    elementwise reader (16.6 MB read, 2.2 MB write) per layout ---
        {
            let rows_q = 130_500usize; // * 32 * 4 B = 16.64 MB read
            let qp =
                DeviceBuffer::<u8>::from_host(stream, &vec![0u8; rows_q * 16]).expect("qp alloc");
            let qs = DeviceBuffer::<u8>::from_host(stream, &vec![0u8; rows_q]).expect("qs alloc");
            let read_bytes = rows_q * 32 * 4;
            let mut rc_arms: Vec<(&str, u64)> =
                vec![("reg", base as u64), ("dev", dev.cu_deviceptr())];
            if let Some(cb) = comp_base {
                rc_arms.push(("comp", cb as u64));
            }
            for (tag, pool_ptr) in rc_arms {
                let xv = unsafe {
                    Tensor::<f32>::borrow_raw_parts(
                        pool_ptr,
                        ctx.clone(),
                        vec![(rows_q * 32) as i32],
                        vec![1],
                    )
                };
                let pv = flat_u8(&qp, rows_q * 16);
                let sv = flat_u8(&qs, rows_q);
                for _ in 0..warmup {
                    gemm.quantize_rows(&xv, &pv, &sv, rows_q, 32)
                        .expect("quantize warm");
                }
                stream.synchronize().expect("sync");
                let mut t = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let start = stream.record_event(timing()).expect("event");
                    gemm.quantize_rows_async(&xv, &pv, &sv, rows_q, 32)
                        .expect("quantize timed");
                    let end = stream.record_event(timing()).expect("event");
                    t.push(start.elapsed_ms(&end).expect("elapsed"));
                }
                let mut s = t.clone();
                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mean = s.iter().sum::<f32>() / s.len() as f32;
                let gbps = read_bytes as f64 / (mean as f64 * 1e-3) / 1e9;
                println!(
                    "BWLADDER|{label}|{tag}|quantize-ceiling|mean_ms={mean:.4}|med_ms={:.4}|read_gbps={gbps:.2}|read_bytes={read_bytes}",
                    s[s.len() / 2]
                );
            }
        }
        println!(
            "BWLADDER|{label}|grid|programs={}|(G=10,g16={g16},L2={l2_bytes}B,pool={pool_bytes}B)",
            g * (n / 8)
        );
    }
    println!("BWLADDER|done");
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
        Tensor::borrow_raw_parts(
            buf.cu_deviceptr(),
            ctx.clone(),
            vec![buf.len() as i32],
            vec![1],
        )
    }
}

fn ids_dev_for(stream: &cuda_core::Stream, ids: &[i32]) -> cuda_core::DeviceBuffer<i32> {
    cuda_core::DeviceBuffer::<i32>::from_host(stream, ids).unwrap()
}

/// #50 rung 6 — the LAYOUT MATRIX (NEMO_PROBE_LAYOUT=1): the rung-2/5
/// kernel classes against the three memory layouts the TP design chooses
/// between:
///   reg  — anon mmap + cuMemHostRegister(DEVICEMAP) (the engine path),
///   comp — + ibv reg_mr BEFORE the CUDA registration (the round-32/33
///          composite, the TP expert-home class; needs the uverbs
///          feature),
///   dev  — cudaMalloc'd (DeviceBuffer).
/// Kernels: the kpar8_db Q6K GEMV at the GDP concat shape (n=18528,
/// kb=24 — the trunk-projection class, 203 GB/s recorded at rung 1; the
/// rung-6 OOB fix pins x at kb*256=6144, see the part-1 comment) and
/// the row-selective activation tail (quantize_rows_sel + the FUSED
/// relu_clamp_sq_quantize_rows_sel at the bridge shapes, r=10 of
/// rows=160). The rung-3 discriminator measured reg ≡ dev at ±5% at the
/// 8-wide mma class; its recorded caveat stands: a page-class tax could
/// grow at the classes the engine runs today. Same-bytes bit-identity
/// gates every arm against the dev arm — timings on garbage are void.
fn layout_matrix(
    gemm: &CutileMxfp4Gemm,
    stream: &Arc<cuda_core::Stream>,
    ctx: &Arc<cuda_core::Context>,
) {
    use cuda_core::DeviceBuffer;

    let getenv_num = |k: &str, d: usize| -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(d)
    };
    let iters = getenv_num("NEMO_PROBE_LAYOUT_ITERS", 20);
    let runs = getenv_num("NEMO_PROBE_LAYOUT_RUNS", 3);
    let warmup = 3usize;
    let timing = || Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
    let sym_reg: unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32 = sym2!(
        unsafe extern "C" fn(*mut std::ffi::c_void, usize, u32) -> i32,
        ["cuMemHostRegister_v2", "cuMemHostRegister"]
    );

    // a page-aligned anon MAP_POPULATE pool + cuMemHostRegister(DEVICEMAP).
    // register FIRST, write SECOND (the round-33 composite protocol).
    let mk_reg_pool = |len: usize| -> usize {
        let reg_len = len.div_ceil(4096) * 4096;
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reg_len + 131072,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                -1,
                0,
            )
        };
        assert!(raw != libc::MAP_FAILED, "layout: mmap failed");
        let base = ((raw as usize) + 65535) & !65535;
        let rc = unsafe { sym_reg(base as *mut std::ffi::c_void, reg_len, 0x2) };
        assert_eq!(rc, 0, "layout: cuMemHostRegister rc={rc} (fail closed)");
        base
    };
    // the composite: the same pool, but ibv reg_mr runs BEFORE the CUDA
    // registration (CUDA-first breaks reg_mr, EFAULT). The uverbs context
    // is stashed for the process lifetime — dropping it tears the MR down.
    #[cfg(feature = "uverbs")]
    let mut uv_hold: Vec<tp_ring::uverbs::UvContext> = Vec::new();
    #[cfg(feature = "uverbs")]
    let mut mk_comp_pool = |len: usize| -> usize {
        let reg_len = len.div_ceil(4096) * 4096;
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reg_len + 131072,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                -1,
                0,
            )
        };
        assert!(raw != libc::MAP_FAILED, "layout: composite mmap failed");
        let base = ((raw as usize) + 65535) & !65535;
        let devname = std::env::var("NEMO_PROBE_UVDEV").unwrap_or_else(|_| "mlx5_0".into());
        let uv = tp_ring::uverbs::UvContext::open(&devname)
            .expect("layout: composite UvContext::open (fail closed)");
        uv.reg_mr(
            base as *mut u8,
            reg_len,
            tp_ring::uverbs::ACCESS_LOCAL_WRITE,
        )
        .expect("layout: composite reg_mr (fail closed)");
        let rc = unsafe { sym_reg(base as *mut std::ffi::c_void, reg_len, 0x2) };
        assert_eq!(
            rc, 0,
            "layout: composite cuMemHostRegister rc={rc} (fail closed)"
        );
        uv_hold.push(uv);
        base
    };

    let flat_u32 = |p: u64, len: usize| -> Arc<Tensor<u32>> {
        Arc::new(unsafe {
            Tensor::<u32>::borrow_raw_parts(p, ctx.clone(), vec![len as i32], vec![1])
        })
    };
    let flat_f32 = |p: u64, len: usize| -> Arc<Tensor<f32>> {
        Arc::new(unsafe {
            Tensor::<f32>::borrow_raw_parts(p, ctx.clone(), vec![len as i32], vec![1])
        })
    };
    let flat_u8 = |p: u64, len: usize| -> Arc<Tensor<u8>> {
        Arc::new(unsafe {
            Tensor::<u8>::borrow_raw_parts(p, ctx.clone(), vec![len as i32], vec![1])
        })
    };

    // ---- part 1: the kpar8_db Q6K GEMV at the concat shape ----------------
    let n = 18528usize;
    // The recorded rung-6 shape (kept so its numbers reproduce 1:1):
    // kb=24 blocks x 256 elems = a [18528, 6144] GEMV. NOTE: 2x the
    // engine's real GDP concat blob [18528, 12, 53] (k=3072) -- the
    // historical "k=3072 / 128" comment divided by the wrong constant
    // (Q6K_QK is 256), and the half-length x it produced was the rung-6
    // OOB: the kernel reads ALL kb*256 activation elements (the Lean
    // contract `x.len() >= k_blocks * 256`) -- 3072 elements past the
    // allocation, into the adjacent out buffer racing the kernel's own
    // writes (issue #50 rung 6).
    let kb = 24usize;
    let blob_u32 = n * kb * 53;
    let blob_bytes = blob_u32 * 4;
    let q6k = tempura_kernels::oxide_q6k_gemv_host::OxideQ6kGemv::try_load(stream.clone());
    if let Some(q6k) = &q6k {
        let mut seed = 0x9696u64;
        let packed: Vec<u32> = (0..blob_u32)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 32) as u32
            })
            .collect();
        let dev_blob: Arc<Tensor<u32>> =
            cutile::api::copy_host_vec_to_device(&Arc::new(packed.clone()))
                .sync_on(stream)
                .expect("layout: blob up")
                .into();
        let x: Vec<f32> = {
            // kb*256 elements: the ramp covers the engine's real k=3072,
            // the tail zero-padded (encode_q6k_padded's own k_store
            // contract -- padded weights read against zero x).
            let mut v = vec![0.0f32; kb * 256];
            for (i, e) in v.iter_mut().take(3072).enumerate() {
                *e = i as f32 * 1e-3;
            }
            v
        };
        let x_dev: Arc<Tensor<f32>> = cutile::api::copy_host_vec_to_device(&Arc::new(x))
            .sync_on(stream)
            .expect("layout: x up")
            .into();
        let reg_base = mk_reg_pool(blob_bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(
                packed.as_ptr() as *const u8,
                reg_base as *mut u8,
                blob_bytes,
            );
        }
        let reg_blob = flat_u32(reg_base as u64, blob_u32);
        #[cfg(feature = "uverbs")]
        let comp_blob: Option<Arc<Tensor<u32>>> = {
            let b = mk_comp_pool(blob_bytes);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    packed.as_ptr() as *const u8,
                    b as *mut u8,
                    blob_bytes,
                );
            }
            println!("LAYOUT|kpar8_db_q6k|composite|base={b:#x}|len={blob_bytes}");
            Some(flat_u32(b as u64, blob_u32))
        };
        #[cfg(not(feature = "uverbs"))]
        let comp_blob: Option<Arc<Tensor<u32>>> = None;

        let mut arms: Vec<(&str, Arc<Tensor<u32>>)> =
            vec![("dev", dev_blob.clone()), ("reg", reg_blob)];
        if let Some(cb) = &comp_blob {
            arms.push(("comp", cb.clone()));
        }

        // timing: the part-0b protocol (Instant around the launch loop —
        // incl_alloc_sync_overhead, comparable with the 203.2 GB/s record)
        let bytes = (blob_bytes + kb * 256 * 4) as f64;
        let mut outputs: Vec<(&str, Vec<f32>)> = Vec::new();
        for (tag, blob) in &arms {
            for _ in 0..warmup {
                let _ = q6k.forward_ptx_db_d2d(&x_dev, blob, n, kb);
            }
            for run in 0..runs {
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = q6k.forward_ptx_db_d2d(&x_dev, blob, n, kb);
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let gbps = bytes / (ms * 1e-3) / 1e9;
                println!(
                    "LAYOUT|kpar8_db_q6k|{tag}|run{run}|mean_ms={ms:.4}|GBps={gbps:.1}|incl_alloc_sync_overhead=true|n={n}|kb={kb}"
                );
            }
            // the gate call: one synced launch, keep the output
            let out = q6k
                .forward_ptx_db_d2d(&x_dev, blob, n, kb)
                .expect("layout: gate gemv");
            stream.synchronize().expect("sync");
            let got = out.clone().to_host_vec().sync_on(stream).expect("d2h");
            outputs.push((*tag, got));
        }
        // bit-identity gate vs the dev arm (same kernel, same bytes ->
        // same bits; a layout that changes them voids the timings)
        let dev_out = &outputs[0].1;
        for (tag, got) in &outputs[1..] {
            let mism: Vec<(usize, f32, f32)> = got
                .iter()
                .zip(dev_out.iter())
                .enumerate()
                .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
                .map(|(i, (a, b))| (i, *a, *b))
                .collect();
            println!(
                "LAYOUT|kpar8_db_q6k|{tag}|gate|mismatches={}/{}|{}",
                mism.len(),
                got.len(),
                if mism.is_empty() { "PASS" } else { "FAIL" }
            );
            // diagnostic (the gate's triage): WHERE the mismatches land —
            // a tail cluster = the OOB-overfetch class; scattered = a
            // coherence/race class. NEMO_PROBE_LAYOUT_DUMP=1 prints rows.
            if !mism.is_empty() {
                let idx: Vec<usize> = mism.iter().map(|(i, _, _)| *i).collect();
                let bucket = |i: usize| i * 8 / got.len();
                let mut hist = vec![0usize; 8];
                for &i in &idx {
                    hist[bucket(i)] += 1;
                }
                let spread = idx.last().unwrap() - idx[0];
                println!(
                    "LAYOUT|kpar8_db_q6k|{tag}|gate|first={} last={} spread={}|hist8={:?}|firstvals={:?}",
                    idx[0],
                    idx.last().unwrap(),
                    spread,
                    hist,
                    if std::env::var("NEMO_PROBE_LAYOUT_DUMP").is_ok() {
                        mism.iter().take(6).cloned().collect::<Vec<_>>()
                    } else {
                        vec![]
                    }
                );
            }
            if !mism.is_empty() {
                println!("FAIL: layout gate — timings on garbage are void");
                // NEMO_PROBE_LAYOUT_STRICT=0: record-and-continue (the
                // diagnostic mode for the mismatch triage); the default
                // stays fail-closed.
                if std::env::var("NEMO_PROBE_LAYOUT_STRICT")
                    .map(|v| v != "0")
                    .unwrap_or(true)
                {
                    std::process::exit(1);
                }
            }
        }
    } else {
        println!("LAYOUT|kpar8_db_q6k|NOT-LOADED");
    }

    // ---- part 2: the row-selective activation tail at the bridge shapes --
    // quant_x (k=768, the latent) and the FUSED clamp+quantize (k=4096,
    // the up output) — r=10 valid rows of the g16=160 padding, tb=8 (the
    // shipped class). All-uniform arms: x + packed + scales on the SAME
    // layout (the whole activation working set on one page class).
    let rows = 160usize;
    let r = 10usize;
    let tb = 8usize;
    let row_src: Vec<i32> = (0..r).map(|i| (i * 16) as i32).collect();
    let row_src_dev = DeviceBuffer::<i32>::from_host(stream, &row_src).expect("layout: rs");
    let row_src_t = Arc::new(unsafe {
        Tensor::<i32>::borrow_raw_parts(
            row_src_dev.cu_deviceptr(),
            ctx.clone(),
            vec![r as i32],
            vec![1],
        )
    });
    for &(k, fused) in &[(768usize, false), (4096usize, true)] {
        let x_bytes = rows * k * 4;
        let p_bytes = rows * k / 2;
        let s_bytes = rows * k / 32;
        let pool_bytes = x_bytes + p_bytes + s_bytes;
        let mk_xh = || -> Vec<f32> {
            (0..rows * k)
                .map(|i| ((i % 997) as f32 * 0.017).sin() * 0.9)
                .collect()
        };
        // dev arm
        let xh = mk_xh();
        let dev_x = cutile::api::copy_host_vec_to_device(&Arc::new(xh.clone()))
            .sync_on(stream)
            .expect("layout: dev x")
            .into();
        let dev_p = DeviceBuffer::<u8>::from_host(stream, &vec![0u8; p_bytes]).expect("dp");
        let dev_s = DeviceBuffer::<u8>::from_host(stream, &vec![0u8; s_bytes]).expect("ds");
        let dev_pv = Arc::new(unsafe {
            Tensor::<u8>::borrow_raw_parts(
                dev_p.cu_deviceptr(),
                ctx.clone(),
                vec![p_bytes as i32],
                vec![1],
            )
        });
        let dev_sv = Arc::new(unsafe {
            Tensor::<u8>::borrow_raw_parts(
                dev_s.cu_deviceptr(),
                ctx.clone(),
                vec![s_bytes as i32],
                vec![1],
            )
        });
        // reg arm: one pool [x | packed | scales]
        let reg_base = mk_reg_pool(pool_bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(xh.as_ptr() as *const u8, reg_base as *mut u8, x_bytes);
        }
        let reg_x = flat_f32(reg_base as u64, rows * k);
        let reg_p = flat_u8(reg_base as u64 + x_bytes as u64, p_bytes);
        let reg_s = flat_u8(reg_base as u64 + (x_bytes + p_bytes) as u64, s_bytes);
        // comp arm
        #[cfg(feature = "uverbs")]
        let comp_arm: Option<(Arc<Tensor<f32>>, Arc<Tensor<u8>>, Arc<Tensor<u8>>)> = {
            let b = mk_comp_pool(pool_bytes);
            unsafe {
                std::ptr::copy_nonoverlapping(xh.as_ptr() as *const u8, b as *mut u8, x_bytes);
            }
            println!("LAYOUT|rowsel|k={k}|composite|base={b:#x}|len={pool_bytes}");
            Some((
                flat_f32(b as u64, rows * k),
                flat_u8(b as u64 + x_bytes as u64, p_bytes),
                flat_u8(b as u64 + (x_bytes + p_bytes) as u64, s_bytes),
            ))
        };
        #[cfg(not(feature = "uverbs"))]
        let comp_arm: Option<(Arc<Tensor<f32>>, Arc<Tensor<u8>>, Arc<Tensor<u8>>)> = None;

        let mut arms: Vec<(&str, Arc<Tensor<f32>>, Arc<Tensor<u8>>, Arc<Tensor<u8>>)> =
            vec![("dev", dev_x, dev_pv, dev_sv), ("reg", reg_x, reg_p, reg_s)];
        if let Some((cx, cp, cs)) = &comp_arm {
            arms.push(("comp", cx.clone(), cp.clone(), cs.clone()));
        }

        let read_bytes = (r * k * 4) as f64;
        let launch_quant = |x: &Tensor<f32>, p: &Tensor<u8>, s: &Tensor<u8>, fused: bool| {
            if fused {
                gemm.relu_clamp_sq_quantize_rows_sel_async(
                    x, p, s, &row_src_t, r, rows, k, 16.0, tb,
                )
            } else {
                gemm.quantize_rows_sel_async(x, p, s, &row_src_t, r, rows, k, tb)
            }
        };
        for (tag, x, p, s) in &arms {
            for _ in 0..warmup {
                launch_quant(x, p, s, fused).expect("warm");
            }
            stream.synchronize().expect("sync");
            for run in 0..runs {
                let mut t = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let start = stream.record_event(timing()).expect("event");
                    launch_quant(x, p, s, fused).expect("quant timed");
                    let end = stream.record_event(timing()).expect("event");
                    t.push(start.elapsed_ms(&end).expect("elapsed"));
                }
                let mut sorted = t.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mean = sorted.iter().sum::<f32>() / sorted.len() as f32;
                let gbps = read_bytes / (mean as f64 * 1e-3) / 1e9;
                println!(
                    "LAYOUT|rowsel|k={k}|fused={fused}|{tag}|run{run}|mean_ms={mean:.4}|med_ms={:.4}|read_gbps={gbps:.2}|r={r}|rows={rows}",
                    sorted[sorted.len() / 2]
                );
            }
        }
        // bit-identity gate: every arm's packed+scales == the dev arm's
        let mut gate: Vec<(&str, Vec<u8>, Vec<u8>)> = Vec::new();
        for (tag, x, p, s) in &arms {
            launch_quant(x, p, s, fused).expect("gate quant");
            stream.synchronize().expect("sync");
            let gp = p.clone().to_host_vec().sync_on(stream).expect("d2h p");
            let gs = s.clone().to_host_vec().sync_on(stream).expect("d2h s");
            gate.push((*tag, gp, gs));
        }
        let (dp, ds) = (&gate[0].1, &gate[0].2);
        for (tag, gp, gs) in &gate[1..] {
            let mism = gp.iter().zip(dp.iter()).filter(|(a, b)| a != b).count()
                + gs.iter().zip(ds.iter()).filter(|(a, b)| a != b).count();
            println!(
                "LAYOUT|rowsel|k={k}|fused={fused}|{tag}|gate|mismatches={mism}|{}",
                if mism == 0 { "PASS" } else { "FAIL" }
            );
            if mism != 0 {
                println!("FAIL: layout gate — timings on garbage are void");
                if std::env::var("NEMO_PROBE_LAYOUT_STRICT")
                    .map(|v| v != "0")
                    .unwrap_or(true)
                {
                    std::process::exit(1);
                }
            }
        }
    }
    println!("LAYOUT DONE");
}
