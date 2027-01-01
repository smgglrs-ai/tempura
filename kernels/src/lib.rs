//! NOTE: aarch64 needs nightly feature gates for NEON f16 / dotprod intrinsics
//! (stdarch_neon_f16, f16, stdarch_neon_dotprod) and the ARM yield hint
//! (stdarch_arm_hints). The repo toolchain pin is the org floor stable
//! 1.101.0; aarch64 builds resolve the pinned nightly (nightly-2026-04-03)
//! via RUSTUP_TOOLCHAIN env pins in the GB10 build scripts — a
//! stable-channel aarch64 build fails HERE with E0554 (tracked debt #58).
//! x86_64 builds are unaffected.
#![cfg_attr(target_arch = "aarch64", feature(stdarch_neon_f16))]
#![cfg_attr(target_arch = "aarch64", feature(stdarch_neon_dotprod))]
#![cfg_attr(target_arch = "aarch64", feature(stdarch_arm_hints))]
#![cfg_attr(target_arch = "aarch64", feature(f16))]

pub use tempura_kernel_api::{
    AllReduce, Attention, AttentionMode, CompressedKV, DeltaNet, Dequantize, GuidedDecoder,
    KernelError, KvCacheCompressor, LayerNorm, MatMul, MatMulQ, QuantDtype, QuantizedTensor,
    RMSNorm, Result, RoPE, Sampler, SamplingParams, VerificationTier, VerifiedEquivalent,
    I2S_BLOCK_BYTES, I2S_BLOCK_SIZE, Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE, Q4K_GROUPS, Q4K_GROUP_SIZE,
    Q5K_BLOCK_BYTES, Q5K_BLOCK_SIZE, Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE, Q6K_GROUPS, Q6K_GROUP_SIZE,
};

pub use ggml::kernel_table;
pub mod activations;
pub mod allreduce;
pub mod attention;
#[cfg(feature = "cutile")]
pub mod cutile_attention;
#[cfg(feature = "cutile")]
pub mod cutile_cksum;
#[cfg(feature = "cutile")]
pub mod cutile_deltanet;
#[cfg(feature = "cutile")]
pub mod cutile_device_weights;
#[cfg(feature = "cutile")]
pub mod cutile_elementwise;
#[cfg(feature = "cutile")]
pub mod cutile_flash_attention;
#[cfg(feature = "cutile")]
pub mod cutile_hadamard;
#[cfg(feature = "cutile")]
pub mod cutile_matmul;
#[cfg(feature = "cutile")]
pub mod cutile_matmul_host;
#[cfg(feature = "cutile")]
pub mod cutile_mla;
#[cfg(feature = "cutile")]
pub mod cutile_mxfp4;
#[cfg(feature = "cutile")]
pub mod cutile_nemo_attn;
#[cfg(feature = "cutile")]
pub mod cutile_paged_gather;
#[cfg(feature = "cutile")]
pub mod cutile_qsa;
#[cfg(feature = "cutile")]
pub mod cutile_quantized_gemm;
#[cfg(feature = "cutile")]
pub mod cutile_qwen4;
#[cfg(feature = "cutile")]
pub mod cutile_rmsnorm;
#[cfg(feature = "cutile")]
pub mod cutile_rope;
/// Pure split-K decode-attention scheduling math (ungated: Kani-verified).
pub mod decode_attn_splitk;
pub mod gpu_block_layout;
pub mod gpu_capabilities;
#[cfg(feature = "cutile")]
pub mod greedy_argmax;
#[cfg(feature = "cutile")]
pub mod kv_scatter_write;
#[cfg(feature = "cutile")]
pub mod moe_route_ptx;
#[cfg(feature = "cutile")]
pub mod oxide_decode_attn_host;
pub mod oxide_ptx_fingerprint;
#[cfg(feature = "cutile")]
pub mod oxide_q2_gemv_host;
#[cfg(feature = "cutile")]
pub mod oxide_q4k_gemv_host;
#[cfg(feature = "cutile")]
pub mod oxide_q6k_gemv_host;
#[cfg(feature = "cutile")]
pub mod pool_dbg;
#[cfg(feature = "cutile")]
pub mod pool_poison;
pub mod q4k_batch_sm120_ptx;
pub mod q4k_fused_silu_v4_ptx;
#[cfg(feature = "cutile")]
pub mod q4k_gemv_v4_ptx;
pub mod q4k_mma128_batch_sm120_ptx;
pub mod q4k_mma128w_batch_sm120_ptx;
pub mod q4k_mma_batch_sm120_ptx;
pub mod q4k_mmq_batch_sm120_ptx;
pub mod q4k_streamk_batch_sm120_ptx;
#[cfg(feature = "cutile")]
pub mod q6k_batch_sm120_ptx;
pub mod q6k_gemv_v4_ptx;
pub mod q6k_mma128_batch_sm120_ptx;
pub mod q6k_mmq_batch_sm120_ptx;
#[cfg(feature = "cutile")]
pub mod qsa_topk_ptx;

/// Set while the qwen4 m=1 decode CUDA graph capture pass records:
/// pool misses (synced allocs) are capture-illegal -- the take_buf
/// paths panic with the missing size instead of a cryptic driver error.
static Q4_CAPTURE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_q4_capture_active(on: bool) {
    Q4_CAPTURE_ACTIVE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn q4_capture_active() -> bool {
    Q4_CAPTURE_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}
pub mod deltanet;
pub mod dispatch;
pub mod e4m3;
pub mod f16_gemv;
pub mod fp8_sim;
pub mod fused;
pub mod ggml;
#[cfg(all(feature = "cuda", not(feature = "cutile")))]
pub mod gpu;
pub mod guided;
pub mod idiomatic;
pub mod inference_pool;
pub mod kv_quant_sim;
pub mod layernorm;
pub mod marlin_cast_ptx;
#[cfg(feature = "cutile")]
pub mod marlin_dispatch;
pub mod matmul;
pub mod moe;
pub mod mxfp4;
#[cfg(feature = "cutile")]
pub mod mxfp4_dispatch;
#[cfg(feature = "cutile")]
pub mod mxfp4_quant_ptx;
#[cfg(feature = "npu-intel")]
pub mod npu;
#[cfg(feature = "openmp")]
pub mod openmp_gemv;
pub mod portable_math;
#[allow(dead_code)]
pub mod quantized;
pub mod rmsnorm;
pub mod rope;
pub mod sampler_advanced;
pub mod sampler_chain;
pub mod sampling;
pub mod thread_pool;
pub mod tl2;
pub mod turboquant;
pub mod verification_manifest;
