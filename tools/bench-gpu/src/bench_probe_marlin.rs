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
