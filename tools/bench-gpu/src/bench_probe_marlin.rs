// bench-probe-marlin -- the vendored-marlin correctness gates (#57 rung 2b).
//
// Arms:
//   1. The repack byte-identity: the Rust-staged checkpoint forms through
//      the vendored gptq/awq repack kernels MUST be byte-identical to
//      vLLM 0.36.0's own `gptq_marlin_repack`/`awq_marlin_repack` outputs
//      (engine/tests/marlin-fixtures).
//   2. The golden gemm matrix: 5 classes (gptqsym/gptqasym/awq/nvfp4/mxfp4)
//      x m {1, 8, 64} -- staged + repacked + launched through the Rust
//      dispatch port (the marlin_mm port), byte-identical to vLLM's own
//      `marlin_gemm` outputs. This gates the WHOLE chain: staging ports,
//      cubin loading, symbol construction, launcher heuristics, param
//      marshalling.
//   3. Random-data arms at census shapes (n=128, k=896, g=128): the
//      GPTQ-ASYM class against the f32 reference dequant matmul
//      (tempura_engine::w4a16::gptq_dequant_f32) -- the f16-association
//      band (vLLM's own kernel test uses max_diff < 0.04 on f16 data;
//      we record the measured max and rel).
//
// Why random data: uniform/simple data cannot catch layout bugs (the
// mxf4-gemv / q4k-streamk lessons) -- but the golden arms are the primary
// gates here (bit-pinned vs vLLM); the random arms cover the shapes
// BETWEEN goldens.
//
// Run: scripts/gpu-remote.sh bench probe-marlin

use cuda_core::Stream;
use cutile::api;
use cutile::prelude::{DeviceOp, ToHostVec};
use cutile::tensor::Tensor;
use std::sync::Arc;
use tempura_engine::marlin_staging as stage;
use tempura_engine::w4a16::{gptq_dequant_f32, W4a16Config, W4a16Format};
use tempura_kernels::ggml::helpers::{f16_to_f32, f32_to_f16};
use tempura_kernels::marlin_dispatch::{MarlinClass, MarlinKernels};

fn fixture(name: &str) -> Vec<u8> {
    let p = format!(
        "{}/../../engine/tests/marlin-fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&p).unwrap_or_else(|e| panic!("fixture {name}: {e}"))
}

fn u32s(name: &str) -> Vec<u32> {
    fixture(name)
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u16s(name: &str) -> Vec<u16> {
    fixture(name)
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn bits_view(t: &Arc<Tensor<half::f16>>) -> Arc<Tensor<u16>> {
    unsafe {
        Arc::new(Tensor::<u16>::borrow_raw_parts(
            t.device_pointer().cu_deviceptr(),
            t.context().clone(),
            vec![t.size() as i32],
            vec![1],
        ))
    }
}

fn upload<T: cutile::DType + Default + Clone>(host: &[T], stream: &Arc<Stream>) -> Arc<Tensor<T>> {
    api::copy_host_vec_to_device(&Arc::new(host.to_vec()))
        .sync_on(stream)
        .expect("host->device upload")
        .into()
}

fn bytes_of_u16(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|b| b.to_le_bytes()).collect()
}

fn download_u16(t: &Arc<Tensor<u16>>, len: usize, stream: &Arc<Stream>) -> Vec<u16> {
    let host: Vec<u16> = t.to_host_vec().sync_on(stream).expect("download");
    assert_eq!(host.len(), len);
    host
}

struct Arm {
    fails: usize,
}

impl Arm {
    fn check_bytes(&mut self, mine: &[u8], golden: &[u8], what: &str) {
        if mine.len() != golden.len() {
            println!(
                "FAIL {what}: size {} vs golden {}",
                mine.len(),
                golden.len()
            );
            self.fails += 1;
            return;
        }
        let bad = mine.iter().zip(golden).filter(|(a, b)| a != b).count();
        if bad == 0 {
            println!("PASS {what} (byte-identical, {} bytes)", mine.len());
        } else {
            println!("FAIL {what}: {}/{} bytes differ", bad, golden.len());
            self.fails += 1;
        }
    }
}

fn main() {
    let device = Arc::new(cuda_core::Device::new(0).expect("device"));
    let stream: Arc<Stream> = device
        .primary_context()
        .expect("ctx")
        .new_stream()
        .expect("stream");
    let mut kernels = MarlinKernels::try_load(stream.clone()).expect("marlin kernels load");
    println!("marlin arch: {}", kernels.arch());
    let mut arm = Arm { fails: 0 };

    // ---------------- the census int4 fixtures (k=896, n=128, g=128) ----
    let (k, n, g) = (896usize, 128usize, 128usize);

    // GPTQ-ASYM: stage + repack + gemm
    {
        let qw = u32s("gptqasym_qweight.bin");
        let qz = u32s("gptqasym_qzeros.bin");
        let sc = u16s("gptqasym_scales.bin");
        let zp_true = u32s("gptqasym_zp_unpacked.bin")
            .iter()
            .map(|w| (w & 0xF) as u8)
            .collect::<Vec<u8>>();
        let s_staged = stage::marlin_permute_scales_bits(&sc, k, n, g as i64).unwrap();
        let zp_staged = stage::marlin_zero_points(&zp_true, k / g, n).unwrap();
        arm.check_bytes(
            &bytes_of_u16(&s_staged),
            &fixture("gptqasym_b_scales.bin"),
            "gptqasym scale staging",
        );
        let zp_bytes: Vec<u8> = zp_staged.iter().flat_map(|w| w.to_le_bytes()).collect();
        arm.check_bytes(
            &zp_bytes,
            &fixture("gptqasym_b_zeros.bin"),
            "gptqasym zp staging",
        );

        // upload + repack
        let qw_t = upload(&qw, &stream);
        let b_q = kernels.gptq_repack(&qw_t, k, n).expect("gptq repack");
        let b_host: Vec<u32> = b_q
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("repack download");
        let b_bytes: Vec<u8> = b_host.iter().flat_map(|w| w.to_le_bytes()).collect();
        arm.check_bytes(
            &b_bytes,
            &fixture("gptqasym_b_q_weight.bin"),
            "gptqasym repack",
        );

        // gemm at m {1, 8, 64}
        let s_t = upload(&bytes_of_u16(&s_staged), &stream);
        let zp_t = upload(&zp_staged, &stream);
        for m in [1usize, 8, 64] {
            let a_bits = u16s(&format!("gptqasym_a_m{m}.bin"));
            let a_t = upload(&a_bits, &stream);
            let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n])
                .sync_on(&stream)
                .expect("c alloc")
                .into();
            kernels
                .gemm(
                    MarlinClass::GptqAsym,
                    &a_t,
                    &b_q,
                    &s_t,
                    Some(&zp_t),
                    None,
                    &c_t,
                    m,
                    n,
                    k,
                    g as i32,
                )
                .expect("gemm");
            let c = download_u16(&c_t, m * n, &stream);
            arm.check_bytes(
                &bytes_of_u16(&c),
                &fixture(&format!("gptqasym_c_m{m}.bin")),
                &format!("gptqasym gemm m={m}"),
            );
        }
    }

    // GPTQ-SYM: no zp
    {
        let qw = u32s("gptqsym_qweight.bin");
        let sc = u16s("gptqsym_scales.bin");
        let s_staged = stage::marlin_permute_scales_bits(&sc, k, n, g as i64).unwrap();
        let qw_t = upload(&qw, &stream);
        let b_q = kernels.gptq_repack(&qw_t, k, n).expect("gptq repack");
        let s_t = upload(&bytes_of_u16(&s_staged), &stream);
        for m in [1usize, 8, 64] {
            let a_bits = u16s(&format!("gptqsym_a_m{m}.bin"));
            let a_t = upload(&a_bits, &stream);
            let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n])
                .sync_on(&stream)
                .expect("c alloc")
                .into();
            kernels
                .gemm(
                    MarlinClass::GptqSym,
                    &a_t,
                    &b_q,
                    &s_t,
                    None,
                    None,
                    &c_t,
                    m,
                    n,
                    k,
                    g as i32,
                )
                .expect("gemm");
            let c = download_u16(&c_t, m * n, &stream);
            arm.check_bytes(
                &bytes_of_u16(&c),
                &fixture(&format!("gptqsym_c_m{m}.bin")),
                &format!("gptqsym gemm m={m}"),
            );
        }
    }

    // AWQ: the awq repack + zp undo-interleave path
    {
        let qw_bytes = fixture("awq_qweight.bin");
        let qw_i32: Vec<u32> = qw_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let qz = u32s("awq_qzeros.bin");
        let sc = u16s("awq_scales.bin");
        let s_staged = stage::marlin_permute_scales_bits(&sc, k, n, g as i64).unwrap();
        let zp_staged = stage::awq_to_marlin_zero_points(&qz, k / g, n).unwrap();
        let qw_t = upload(&qw_i32, &stream);
        let b_q = kernels.awq_repack(&qw_t, k, n).expect("awq repack");
        let b_host: Vec<u32> = b_q
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("repack download");
        let b_bytes: Vec<u8> = b_host.iter().flat_map(|w| w.to_le_bytes()).collect();
        arm.check_bytes(&b_bytes, &fixture("awq_b_q_weight.bin"), "awq repack");
        let s_t = upload(&bytes_of_u16(&s_staged), &stream);
        let zp_t = upload(&zp_staged, &stream);
        for m in [1usize, 8, 64] {
            let a_bits = u16s(&format!("awq_a_m{m}.bin"));
            let a_t = upload(&a_bits, &stream);
            let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n])
                .sync_on(&stream)
                .expect("c alloc")
                .into();
            kernels
                .gemm(
                    MarlinClass::Awq,
                    &a_t,
                    &b_q,
                    &s_t,
                    Some(&zp_t),
                    None,
                    &c_t,
                    m,
                    n,
                    k,
                    g as i32,
                )
                .expect("gemm");
            let c = download_u16(&c_t, m * n, &stream);
            arm.check_bytes(
                &bytes_of_u16(&c),
                &fixture(&format!("awq_c_m{m}.bin")),
                &format!("awq gemm m={m}"),
            );
        }
    }

    // NVFP4 (fp16 act, global scale) + MXFP4 (bf16 act) at k=256, n=256
    {
        let (k4, n4, g4) = (256usize, 256usize, 16usize);
        let wp = fixture("nvfp4_weight_packed.bin"); // [n, k/2] uint8
        assert_eq!(wp.len(), n4 * (k4 / 2));
        // T.contiguous() -> [k/8, n] int32 view
        let mut qw4 = vec![0u32; (k4 / 8) * n4];
        for r in 0..n4 {
            for c in 0..(k4 / 8) {
                // the int32 view groups FOUR consecutive uint8 bytes per
                // word ([n, k/8] little-endian), then .T -> [k/8, n]
                let base = r * (k4 / 2) + c * 4;
                qw4[c * n4 + r] =
                    u32::from_le_bytes([wp[base], wp[base + 1], wp[base + 2], wp[base + 3]]);
            }
        }
        let qw_t = upload(&qw4, &stream);
        let b_q = kernels.gptq_repack(&qw_t, k4, n4).expect("fp4 repack");
        let b_host: Vec<u32> = b_q
            .clone()
            .to_host_vec()
            .sync_on(&stream)
            .expect("repack download");
        let b_bytes: Vec<u8> = b_host.iter().flat_map(|w| w.to_le_bytes()).collect();
        arm.check_bytes(&b_bytes, &fixture("nvfp4_b_q_weight.bin"), "nvfp4 repack");

        // scales: [n, k/16] e4m3 -> T -> f16 bits -> permute -> S0E5M3
        let sc_raw = fixture("nvfp4_weight_scale.bin");
        let mut t = vec![0u16; (k4 / g4) * n4];
        for r in 0..n4 {
            for c in 0..(k4 / g4) {
                t[c * n4 + r] = stage::e4m3_to_f16_bits(sc_raw[r * (k4 / g4) + c]);
            }
        }
        let permuted = stage::marlin_permute_scales_bits(&t, k4, n4, g4 as i64).unwrap();
        let (s_bytes, sf) = stage::nvfp4_process_scales(&permuted, false).unwrap();
        arm.check_bytes(
            &s_bytes,
            &fixture("nvfp4_b_scales.bin"),
            "nvfp4 scale staging",
        );
        let gs_in = f32::from_le_bytes(
            fixture("nvfp4_global_scale.bin")
                .chunks_exact(4)
                .next()
                .unwrap()
                .try_into()
                .unwrap(),
        );
        let gs_folded = stage::nvfp4_process_global_scale(gs_in, false) / sf;
        let s_t = upload(&s_bytes, &stream);
        for m in [1usize, 8, 64] {
            let a_bits = u16s(&format!("nvfp4_a_m{m}.bin"));
            let a_t = upload(&a_bits, &stream);
            let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n4])
                .sync_on(&stream)
                .expect("c alloc")
                .into();
            kernels
                .gemm(
                    MarlinClass::Nvfp4,
                    &a_t,
                    &b_q,
                    &s_t,
                    None,
                    Some(gs_folded),
                    &c_t,
                    m,
                    n4,
                    k4,
                    g4 as i32,
                )
                .expect("gemm");
            let c = download_u16(&c_t, m * n4, &stream);
            arm.check_bytes(
                &bytes_of_u16(&c),
                &fixture(&format!("nvfp4_c_m{m}.bin")),
                &format!("nvfp4 gemm m={m}"),
            );
        }

        // MXFP4: e8m0 scales, bf16 activations (bits as u16)
        let gm = 32usize;
        let sm_raw = fixture("mxfp4_weight_scale.bin");
        let mut tm = vec![0u8; (k4 / gm) * n4];
        for r in 0..n4 {
            for c in 0..(k4 / gm) {
                tm[c * n4 + r] = sm_raw[r * (k4 / gm) + c];
            }
        }
        let tm16: Vec<u16> = tm.iter().map(|&b| stage::e8m0_to_bf16_bits(b)).collect();
        let perm_m = stage::marlin_permute_scales_bits(&tm16, k4, n4, gm as i64).unwrap();
        let back: Vec<u8> = perm_m
            .iter()
            .map(|&b| stage::bf16_bits_to_e8m0(b))
            .collect();
        let s_m_bytes = stage::mxfp4_process_scales(&back).unwrap();
        arm.check_bytes(
            &s_m_bytes,
            &fixture("mxfp4_b_scales.bin"),
            "mxfp4 scale staging",
        );
        let s_m_t = upload(&s_m_bytes, &stream);
        for m in [1usize, 8, 64] {
            let a_bits = u16s(&format!("mxfp4_a_m{m}.bin")); // bf16 bits
            let a_t = upload(&a_bits, &stream);
            let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n4])
                .sync_on(&stream)
                .expect("c alloc")
                .into();
            kernels
                .gemm(
                    MarlinClass::Mxfp4,
                    &a_t,
                    &b_q,
                    &s_m_t,
                    None,
                    None,
                    &c_t,
                    m,
                    n4,
                    k4,
                    gm as i32,
                )
                .expect("gemm");
            let c = download_u16(&c_t, m * n4, &stream);
            arm.check_bytes(
                &bytes_of_u16(&c),
                &fixture(&format!("mxfp4_c_m{m}.bin")),
                &format!("mxfp4 gemm m={m}"),
            );
        }
    }

    // ---------------- random-data arms (gptq-asym census shape) ---------
    {
        let mut rng = Lcg::new(0x5741524cu64);
        let qw: Vec<u32> = (0..((k / 8) * n)).map(|_| rng.next_u32()).collect();
        let qz: Vec<u32> = (0..((k / g) * (n / 8))).map(|_| rng.next_u32()).collect();
        let sc: Vec<u16> = (0..((k / g) * n))
            .map(|_| f32_to_f16(rng.next_f32() * 0.05 + 0.001))
            .collect();
        // v2 unbiased zeros -> true zp = stored
        let cfg = W4a16Config {
            format: W4a16Format::Gptq,
            bits: 4,
            group_size: g as i64,
            symmetric: false,
            desc_act: false,
            gptq_v2: true,
        };
        let g_idx: Vec<i32> = (0..k).map(|i| (i / g) as i32).collect();
        let mut w = vec![0f32; n * k];
        gptq_dequant_f32(&qw, &sc, &qz, &g_idx, n, k, &cfg, &mut w).expect("dequant");

        // stage (true zp = unpacked stored, v2)
        let mut zp_true = Vec::with_capacity((k / g) * n);
        for r in 0..(k / g) {
            for c in 0..n {
                zp_true.push(((qz[r * (n / 8) + c / 8] >> (4 * (c % 8))) & 0xF) as u8);
            }
        }
        let s_staged = stage::marlin_permute_scales_bits(&sc, k, n, g as i64).unwrap();
        let zp_staged = stage::marlin_zero_points(&zp_true, k / g, n).unwrap();

        let qw_t = upload(&qw, &stream);
        let b_q = kernels.gptq_repack(&qw_t, k, n).expect("repack");
        let s_t = upload(&bytes_of_u16(&s_staged), &stream);
        let zp_t = upload(&zp_staged, &stream);
        for m in [1usize, 8, 64] {
            let a_f32: Vec<f32> = (0..(m * k)).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
            let a_bits: Vec<u16> = a_f32.iter().map(|v| f32_to_f16(*v)).collect();
            let a_t = upload(&a_bits, &stream);
            let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n])
                .sync_on(&stream)
                .expect("c alloc")
                .into();
            kernels
                .gemm(
                    MarlinClass::GptqAsym,
                    &a_t,
                    &b_q,
                    &s_t,
                    Some(&zp_t),
                    None,
                    &c_t,
                    m,
                    n,
                    k,
                    g as i32,
                )
                .expect("gemm");
            let c_bits = download_u16(&c_t, m * n, &stream);
            // f32 reference: A(f32) @ W^T (w is [n][k] row-major)
            let mut max_abs = 0f64;
            let mut max_rel = 0f64;
            for r in 0..m {
                for j in 0..n {
                    let mut acc = 0f64;
                    for i in 0..k {
                        acc += a_f32[r * k + i] as f64 * w[j * k + i] as f64;
                    }
                    let got = f16_to_f32(c_bits[r * n + j]) as f64;
                    let abs = (got - acc).abs();
                    let rel = abs / acc.abs().max(1e-6);
                    max_abs = max_abs.max(abs);
                    max_rel = max_rel.max(rel);
                }
            }
            // the f16-association class: dequant values are exact in f16
            // (4-bit ints x f16 scales, products exact in f32) so the
            // divergence is the f16 A rounding + mma association order
            println!("INFO gptqasym-random m={m}: max_abs={max_abs:.6} max_rel={max_rel:.6}");
            if max_abs >= 0.04 {
                println!("FAIL gptqasym-random m={m}: max_abs {max_abs} >= 0.04");
                arm.fails += 1;
            } else {
                println!("PASS gptqasym-random m={m} (abs {max_abs:.6} < 0.04)");
            }
        }
    }

    // ---------------- the o_proj shape (m=257, n=896, k=896, asym) ------
    // The engine's first-diverging op: the golden arms cover n=128/n=4864
    // but never n=896 with the two-launch m-split (257 = 256 + 1).
    {
        let m = 257usize;
        let mut rng = Lcg::new(0x5741524du64);
        let qw: Vec<u32> = (0..((k / 8) * n)).map(|_| rng.next_u32()).collect();
        let qz: Vec<u32> = (0..((k / g) * (n / 8))).map(|_| rng.next_u32()).collect();
        let sc: Vec<u16> = (0..((k / g) * n))
            .map(|_| f32_to_f16(rng.next_f32() * 0.05 + 0.001))
            .collect();
        let cfg = W4a16Config {
            format: W4a16Format::Gptq,
            bits: 4,
            group_size: g as i64,
            symmetric: false,
            desc_act: false,
            gptq_v2: true,
        };
        let g_idx: Vec<i32> = (0..k).map(|i| (i / g) as i32).collect();
        let mut w = vec![0f32; n * k];
        gptq_dequant_f32(&qw, &sc, &qz, &g_idx, n, k, &cfg, &mut w).expect("dequant");
        let mut zp_true = Vec::with_capacity((k / g) * n);
        for r in 0..(k / g) {
            for c in 0..n {
                zp_true.push(((qz[r * (n / 8) + c / 8] >> (4 * (c % 8))) & 0xF) as u8);
            }
        }
        let s_staged = stage::marlin_permute_scales_bits(&sc, k, n, g as i64).unwrap();
        let zp_staged = stage::marlin_zero_points(&zp_true, k / g, n).unwrap();
        let qw_t = upload(&qw, &stream);
        let b_q = kernels.gptq_repack(&qw_t, k, n).expect("repack");
        let s_t = upload(&bytes_of_u16(&s_staged), &stream);
        let zp_t = upload(&zp_staged, &stream);
        let a_f32: Vec<f32> = (0..(m * k)).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
        let a_bits: Vec<u16> = a_f32.iter().map(|v| f32_to_f16(*v)).collect();
        let a_t = upload(&a_bits, &stream);
        let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n])
            .sync_on(&stream)
            .expect("c alloc")
            .into();
        kernels
            .gemm(
                MarlinClass::GptqAsym,
                &a_t,
                &b_q,
                &s_t,
                Some(&zp_t),
                None,
                &c_t,
                m,
                n,
                k,
                g as i32,
            )
            .expect("gemm");
        let c_bits = download_u16(&c_t, m * n, &stream);
        let mut max_abs = 0f64;
        let mut max_rel = 0f64;
        for r in 0..m {
            for j in 0..n {
                let mut acc = 0f64;
                for i in 0..k {
                    acc += a_f32[r * k + i] as f64 * w[j * k + i] as f64;
                }
                let got = f16_to_f32(c_bits[r * n + j]) as f64;
                let abs = (got - acc).abs();
                let rel = abs / acc.abs().max(1e-6);
                max_abs = max_abs.max(abs);
                max_rel = max_rel.max(rel);
            }
        }
        println!("INFO oproj-shape m={m}: max_abs={max_abs:.6} max_rel={max_rel:.6}");
        if max_abs >= 0.04 {
            println!("FAIL oproj-shape m={m}: max_abs {max_abs} >= 0.04");
            arm.fails += 1;
        } else {
            println!("PASS oproj-shape m={m} (abs {max_abs:.6} < 0.04)");
        }
    }

    // ---------------- the strided f32->f16 cast (the engine component) --
    // The engine's activations arrive [m, 1024]-strided with k=896; the
    // probe's golden arms pass f16 bits directly, so the PTX cast was
    // never exercised. Reference: the CPU f32_to_f16 of the strided rows.
    {
        let (m, k, stride) = (257usize, 896usize, 1024usize);
        let mut rng = Lcg::new(0x5A5A5A5Au64);
        let mut a_host = vec![0f32; m * stride];
        for v in a_host.iter_mut() {
            *v = rng.next_f32() * 0.2 - 0.1;
        }
        let a_t = upload(&a_host, &stream);
        let a16_buf: Arc<Tensor<half::f16>> = api::zeros(&[m * k])
            .sync_on(&stream)
            .expect("cast probe a16")
            .into();
        kernels
            .cast_f32_to_f16(&a_t, &a16_buf, m, k, stride)
            .expect("strided cast");
        let got = download_u16(&unsafe { bits_view(&a16_buf) }, m * k, &stream);
        let mut bad = 0usize;
        let mut sub = 0usize;
        for r in 0..m {
            for c in 0..k {
                let src = a_host[r * stride + c];
                let expect = f32_to_f16(src);
                if got[r * k + c] != expect {
                    // the subnormal class: |x| below the f16 normal floor
                    // (2^-14) -- the PTX cvt keeps subnormals, the house
                    // helper rounds them differently; the GEMM contribution
                    // of this class is ~1e-8 (activations, not weights)
                    if src.abs() < 6.103515625e-5 {
                        sub += 1;
                    } else {
                        bad += 1;
                    }
                }
            }
        }
        if sub > 0 {
            println!("INFO strided-cast: {sub} subnormal-class diffs (the f16 normal-floor rounding nuance)");
        }
        if bad == 0 {
            println!("PASS strided-cast (m={m}, k={k}, stride={stride}): bit-identical above the f16 normal floor");
        } else {
            println!("FAIL strided-cast: {bad}/{} elements differ", m * k);
            arm.fails += 1;
        }
    }

    // -------- the REAL checkpoint q_proj (permuted) end-to-end ---------
    // The engine path: the packed map + the split-half permutation +
    // staging + gemm vs the f32-dequant reference (the f32 permutation
    // applied to the dequant). The census checkpoint's L0 q_proj.
    {
        let (n, k, g, head_dim) = (896usize, 896usize, 128usize, 64usize);
        let dir = std::path::Path::new("/data/models/gptq-census/Qwen2.5-0.5B-Instruct-GPTQ-Int4");
        let cfg = W4a16Config {
            format: W4a16Format::Gptq,
            bits: 4,
            group_size: g as i64,
            symmetric: false,
            desc_act: false,
            gptq_v2: false, // v1: stored zeros are +1 biased
        };
        let mut packed = tempura_engine::w4a16::read_packed_dir(dir, &cfg).expect("read packed");
        let p = packed
            .remove("model.layers.0.self_attn.q_proj.weight")
            .expect("q_proj packed");

        // the reference: dequant (v1 semantics) then the f32 permutation
        let qz_words: Vec<u32> = p
            .qzeros
            .as_ref()
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let g_idx: Vec<i32> = (0..k).map(|i| (i / g) as i32).collect();
        let sc_bits: Vec<u16> = p
            .scales
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let qw_words: Vec<u32> = p
            .qweight
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut w_ref = vec![0f32; n * k];
        gptq_dequant_f32(
            &qw_words, &sc_bits, &qz_words, &g_idx, n, k, &cfg, &mut w_ref,
        )
        .expect("dequant");
        let half = head_dim / 2;
        let old_row = |j: usize| -> usize {
            let (h, d) = (j / head_dim, j % head_dim);
            if d < half {
                h * head_dim + 2 * d
            } else {
                h * head_dim + 2 * (d - half) + 1
            }
        };
        let mut w_perm = vec![0f32; n * k];
        if std::env::var("TEMPURA_PROBE_NOPERM").is_ok() {
            w_perm.copy_from_slice(&w_ref);
        } else {
            for j in 0..n {
                w_perm[j * k..(j + 1) * k]
                    .copy_from_slice(&w_ref[old_row(j) * k..(old_row(j) + 1) * k]);
            }
        }

        // the marlin path: my packed permutation + staging + gemm
        let mut packed_map = std::collections::HashMap::new();
        packed_map.insert("model.layers.0.self_attn.q_proj.weight".to_string(), p);
        let mut qw_holder = tempura_engine::weights::QuantizedWeights::empty();
        qw_holder.w4a16_packed = Some(packed_map);
        if std::env::var("TEMPURA_PROBE_NOPERM").is_err() {
            qw_holder.permute_w4a16_packed_qk(
                "model.layers.0.self_attn.q_proj.weight",
                n,
                head_dim,
            );
        }
        let p2 = qw_holder
            .w4a16_packed
            .as_ref()
            .unwrap()
            .get("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .clone();
        let qw2: Vec<u32> = p2
            .qweight
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let sc2: Vec<u16> = p2
            .scales
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let qz2: Vec<u32> = p2
            .qzeros
            .as_ref()
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // true zp (v1: stored - 1)
        let rows = k / g;
        let mut zp_true = Vec::with_capacity(rows * n);
        for r in 0..rows {
            for c in 0..n {
                let mut z = (qz2[r * (n / 8) + c / 8] >> (4 * (c % 8))) & 0xF;
                z = (z + 1) & 0xF; // v1: llama.cpp zeros += 1
                zp_true.push(z as u8);
            }
        }
        let s_staged = stage::marlin_permute_scales_bits(&sc2, k, n, g as i64).unwrap();
        let zp_staged = stage::marlin_zero_points(&zp_true, rows, n).unwrap();
        let qw_t = upload(&qw2, &stream);
        let b_q = kernels.gptq_repack(&qw_t, k, n).expect("repack");
        let s_t = upload(&bytes_of_u16(&s_staged), &stream);
        let zp_t = upload(&zp_staged, &stream);
        // A: m=257 random f32 -> f16 bits (contiguous, like the probe)
        let m = 257usize;
        let mut rng = Lcg::new(0x51C0FFEEu64);
        let a_f32: Vec<f32> = (0..(m * k)).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
        let a_bits: Vec<u16> = a_f32.iter().map(|v| f32_to_f16(*v)).collect();
        let a_t = upload(&a_bits, &stream);
        let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n])
            .sync_on(&stream)
            .expect("c alloc")
            .into();
        kernels
            .gemm(
                MarlinClass::GptqAsym,
                &a_t,
                &b_q,
                &s_t,
                Some(&zp_t),
                None,
                &c_t,
                m,
                n,
                k,
                g as i32,
            )
            .expect("gemm");
        let c_bits = download_u16(&c_t, m * n, &stream);
        let mut max_abs = 0f64;
        for r in 0..m {
            for j in 0..n {
                let mut acc = 0f64;
                for i in 0..k {
                    acc += a_f32[r * k + i] as f64 * w_perm[j * k + i] as f64;
                }
                let got = f16_to_f32(c_bits[r * n + j]) as f64;
                max_abs = max_abs.max((got - acc).abs());
            }
        }
        println!("INFO real-qproj m={m}: max_abs={max_abs:.6}");
        if max_abs < 0.04 {
            println!("PASS real-qproj (the engine path is sound end-to-end)");
        } else {
            println!("FAIL real-qproj: max_abs {max_abs:.6} >= 0.04");
            arm.fails += 1;
        }
    }

    // -------- the REAL parasail nvfp4 q_proj end-to-end -------------
    // The engine path on real data: the loader's dequant as the reference
    // vs the marlin staging + gemm (the fp4 twin of the real-qproj arm).
    {
        let (n, k, g) = (4096usize, 4096usize, 16usize);
        let dir = std::path::Path::new("/data/models/nvfp4-census/Llama-3.1-8B-Instruct-NVFP4A16");
        let cfg = W4a16Config {
            format: W4a16Format::Nvfp4,
            bits: 4,
            group_size: g as i64,
            symmetric: true,
            desc_act: false,
            gptq_v2: true,
        };
        let packed = tempura_engine::w4a16::read_packed_dir(dir, &cfg).expect("read packed");
        let p = packed
            .get("model.layers.0.self_attn.q_proj.weight")
            .expect("q_proj packed")
            .clone();
        assert_eq!(p.n, n);
        assert_eq!(p.k, k);
        assert_eq!(p.qweight.len(), n * (k / 2));
        assert_eq!(p.scales.len(), n * (k / 16));
        // the reference: the loader's dequant
        let mut w_ref = vec![0f32; n * k];
        {
            // build a PackedTensor for the dequant fn (gs in g_idx)
            let mut pt = tempura_engine::w4a16::PackedTensor::default();
            pt.qweight = p.qweight.clone();
            pt.qweight_shape = vec![n, k / 2];
            pt.scales = p.scales.clone();
            pt.scales_shape = vec![n, k / 16];
            pt.g_idx = p.global_scale.map(|gs| gs.to_le_bytes().to_vec());
            tempura_engine::w4a16::nvfp4_dequant_f32(
                &p.qweight, &p.scales, &pt, n, k, &cfg, &mut w_ref,
            )
            .expect("dequant");
        }
        // the marlin staging (the engine branch, verbatim)
        let mut qw4 = vec![0u32; (k / 8) * n];
        for r in 0..n {
            for c in 0..(k / 8) {
                let base = r * (k / 2) + c * 4;
                qw4[c * n + r] = u32::from_le_bytes([
                    p.qweight[base],
                    p.qweight[base + 1],
                    p.qweight[base + 2],
                    p.qweight[base + 3],
                ]);
            }
        }
        let mut t = vec![0u16; (k / g) * n];
        for r in 0..n {
            for c in 0..(k / g) {
                t[c * n + r] = stage::e4m3_to_f16_bits(p.scales[r * (k / g) + c]);
            }
        }
        let permuted = stage::marlin_permute_scales_bits(&t, k, n, g as i64).unwrap();
        let (s_bytes, sf) = stage::nvfp4_process_scales(&permuted, false).unwrap();
        let gs_raw = p.global_scale.unwrap_or(1.0);
        let gs_in = if gs_raw > 1.0 { 1.0 / gs_raw } else { gs_raw };
        let gs_folded = stage::nvfp4_process_global_scale(gs_in, false) / sf;
        let qw_t = upload(&qw4, &stream);
        let b_q = kernels.gptq_repack(&qw_t, k, n).expect("repack");
        let s_t = upload(&s_bytes, &stream);
        // A: small m for speed (the 8B reference is O(m*n*k) on CPU)
        let m = 8usize;
        let mut rng = Lcg::new(0x515EED01u64);
        let a_f32: Vec<f32> = (0..(m * k)).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
        let a_bits: Vec<u16> = a_f32.iter().map(|v| f32_to_f16(*v)).collect();
        let a_t = upload(&a_bits, &stream);
        let c_t: Arc<Tensor<u16>> = api::zeros(&[m * n])
            .sync_on(&stream)
            .expect("c alloc")
            .into();
        kernels
            .gemm(
                MarlinClass::Nvfp4,
                &a_t,
                &b_q,
                &s_t,
                None,
                Some(gs_folded),
                &c_t,
                m,
                n,
                k,
                g as i32,
            )
            .expect("gemm");
        let c_bits = download_u16(&c_t, m * n, &stream);
        let mut max_abs = 0f64;
        let mut max_rel = 0f64;
        for r in 0..m {
            for j in 0..n {
                let mut acc = 0f64;
                for i in 0..k {
                    acc += a_f32[r * k + i] as f64 * w_ref[j * k + i] as f64;
                }
                let got = f16_to_f32(c_bits[r * n + j]) as f64;
                let abs = (got - acc).abs();
                let rel = abs / acc.abs().max(1e-6);
                max_abs = max_abs.max(abs);
                max_rel = max_rel.max(rel);
            }
        }
        println!(
            "INFO real-nvfp4-qproj m={m}: max_abs={max_abs:.6} max_rel={max_rel:.6} gs={:.3e}",
            p.global_scale.unwrap_or(0.0)
        );
        if max_abs < 0.04 {
            println!("PASS real-nvfp4-qproj (the fp4 engine path is sound end-to-end)");
        } else {
            println!("FAIL real-nvfp4-qproj: max_abs {max_abs:.6} >= 0.04");
            arm.fails += 1;
        }
    }

    println!();
    if arm.fails == 0 {
        println!("probe-marlin: ALL ARMS PASS");
    } else {
        println!("probe-marlin: {} FAILURES", arm.fails);
        std::process::exit(1);
    }
}

/// The house LCG (bench_probe_q6k_batch's) -- deterministic probe data.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed | 1)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn next_f32(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }
}
