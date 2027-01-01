//! W4A16 packed-safetensors checkpoints (GPTQ / AWQ / compressed-tensors)
//! -- tempura#57 rung 1: the Marlin model-support ladder's loader round.
//!
//! "Marlin" is a kernel class, not a file format: GPTQ/AWQ checkpoints ship
//! as safetensors with packed integer weights + F16 scales (+ packed
//! zero-points), and the serving stack repacks them at load. Until this
//! module that family could not arrive AT ALL: the safetensors loader
//! matched only F32/BF16/F16 and reinterpreted every integer tensor as f32
//! bytes (loader.rs `_ =>` arm), and `QuantFormat::{Gptq,Awq}` had zero
//! producers.
//!
//! The dequant semantics are pinned to EXTERNAL oracles, never
//! self-written references:
//! - GPTQ: llama.cpp `dequant_gptq` (conversion/base.py @ a4e5552) --
//!   element `W[j][i]` (HF [n, k] layout) comes from
//!   `scales[g_idx[i]].float() * (qweight_word - qzeros_word).float()`:
//!   K-packed nibbles in `qweight[i/8][j]` (low nibble = i%8==0), N-packed
//!   nibbles in `qzeros[g][j/8]` (low nibble = j%8==0), the v1 zero-point
//!   bias `zeros += 1` for `checkpoint_format == "gptq"` (absent = v1).
//!   Single f32 multiply -- bit-exact by construction.
//! - AWQ: vLLM 0.36 (vLLM is the authority for this family; llama.cpp has
//!   no AWQ branch) -- `awq_dequantize_kernel` (awq_triton.py): qweight
//!   [k, n/8] N-packed with the AWQ interleave: logical slot s reads
//!   physical nibble `[0, 4, 1, 5, 2, 6, 3, 7][s]`; qzeros [k/g, n/8] the
//!   same interleave, NO v1 bias; `(q - z) * s` at the checkpoint's native
//!   F16 precision.
//! - compressed-tensors: RECOGNIZED but fail-closed (no census checkpoint
//!   validated yet; llama.cpp `dequant_packed` semantics are the wiring
//!   target when one lands -- see the tracking note in
//!   docs/status/current.md).
//!
//! The constraint matrix (groomed #57 §1) is ENFORCED, never assumed:
//! bits == 4, GPTQ groups {-1, 32, 64, 128}, desc_act=false only (vLLM
//! 0.36 rejects desc_act=True; a static-ordering checkpoint is the only
//! supported class), AWQ "gemm" version, and per-tensor shape
//! divisibility -- every violation is an error, never a silent
//! reinterpretation.

use std::path::Path;

pub const PACK_FACTOR_4BIT: usize = 32 / 4;

/// The AWQ nibble interleave: logical slot `s` within a packed word reads
/// physical nibble `AWQ_NIBBLE_ORDER[s]` (vLLM awq_triton.py
/// `reverse_awq_order_tensor * 4`).
pub const AWQ_NIBBLE_ORDER: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum W4a16Format {
    Gptq,
    Awq,
    CompressedTensors,
    /// compressed-tensors `nvfp4-pack-quantized` (W4A16 weight-only):
    /// e2m1 pairs + e4m3 group-16 scales + a per-tensor f32 global scale.
    /// The marlin Nvfp4 class (the MXFP4 weight-only twin -- e8m0 scales,
    /// group 32, bf16 activations -- shares the kernel, one config away).
    Nvfp4,
}

/// The full quantization_config parse of a W4A16 checkpoint.
#[derive(Debug, Clone)]
pub struct W4a16Config {
    pub format: W4a16Format,
    pub bits: u8,
    /// {-1, 32, 64, 128}; -1 = one group per output channel.
    pub group_size: i64,
    pub symmetric: bool,
    /// GPTQ only: activation-ordered groups. vLLM 0.36 rejects desc_act
    /// checkpoints; tempura matches (fail closed) rather than guessing a
    /// permutation.
    pub desc_act: bool,
    /// GPTQ only: `checkpoint_format` == "gptq_v2" stores zero-points
    /// unbiased; absent/"gptq" stores them +1 biased (llama.cpp
    /// dequant_gptq's `zeros += 1`).
    pub gptq_v2: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum W4a16Error {
    #[error("unsupported quantization_config: {0}")]
    Unsupported(String),
    #[error("malformed quantization_config: {0}")]
    Malformed(String),
    #[error("tensor {name}: {reason}")]
    Tensor { name: String, reason: String },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

impl W4a16Config {
    /// Parse the `quantization_config` object of an HF config.json,
    /// enforcing the constraint matrix fail-closed. `None` means the
    /// config carries no W4A16 quantization (an f32/bf16/f16 model).
    pub fn from_quantization_config(v: &serde_json::Value) -> Result<Option<Self>, W4a16Error> {
        let Some(obj) = v.as_object() else {
            return Ok(None);
        };
        let method = obj
            .get("quant_method")
            .and_then(|m| m.as_str())
            .ok_or_else(|| {
                W4a16Error::Malformed("quantization_config without quant_method".into())
            })?;
        let bits = obj.get("bits").and_then(|b| b.as_u64()).unwrap_or(4) as u8;
        if bits != 4 {
            // Marlin's constraint set is 4-bit W4A16 (8-bit uint8b128 is a
            // different kernel class); fail closed on everything else.
            return Err(W4a16Error::Unsupported(format!(
                "W4A16 bits={bits}: only 4-bit checkpoints are supported"
            )));
        }
        let group_size = obj
            .get("group_size")
            .and_then(|g| g.as_i64())
            .unwrap_or(128);
        let nvfp4 = obj
            .get("format")
            .and_then(|f| f.as_str())
            .is_some_and(|f| f == "nvfp4-pack-quantized");
        // compressed-tensors nests the group size (config_groups.group_0
        // .weights.group_size); the top level carries none -- the default
        // 128 must not leak into the nvfp4 class (group 16 by definition)
        let group_size = if nvfp4 {
            obj.get("config_groups")
                .and_then(|cg| cg.get("group_0"))
                .and_then(|g0| g0.get("weights"))
                .and_then(|w| w.get("group_size"))
                .and_then(|g| g.as_i64())
                .unwrap_or(16)
        } else {
            group_size
        };
        if !nvfp4 && !matches!(group_size, -1 | 32 | 64 | 128) {
            return Err(W4a16Error::Unsupported(format!(
                "group_size {group_size} not in the Marlin set {{-1, 32, 64, 128}}"
            )));
        }
        match method {
            "gptq" => {
                let desc_act = obj
                    .get("desc_act")
                    .and_then(|d| d.as_bool())
                    .unwrap_or(false);
                if desc_act {
                    return Err(W4a16Error::Unsupported(
                        "GPTQ desc_act=True (activation-ordered groups) is not supported \
                         (vLLM 0.36 rejects it; static activation ordering only)"
                            .into(),
                    ));
                }
                let checkpoint_format = obj
                    .get("checkpoint_format")
                    .and_then(|c| c.as_str())
                    .unwrap_or("gptq");
                if !matches!(checkpoint_format, "gptq" | "gptq_v2") {
                    return Err(W4a16Error::Unsupported(format!(
                        "GPTQ checkpoint_format {checkpoint_format:?} (expected gptq | gptq_v2)"
                    )));
                }
                Ok(Some(Self {
                    format: W4a16Format::Gptq,
                    bits,
                    group_size,
                    symmetric: obj.get("sym").and_then(|s| s.as_bool()).unwrap_or(false),
                    desc_act,
                    gptq_v2: checkpoint_format == "gptq_v2",
                }))
            }
            "awq" => {
                let version = obj
                    .get("version")
                    .and_then(|s| s.as_str())
                    .unwrap_or("gemm");
                if version != "gemm" {
                    return Err(W4a16Error::Unsupported(format!(
                        "AWQ version {version:?}: only the gemm packing is supported"
                    )));
                }
                Ok(Some(Self {
                    format: W4a16Format::Awq,
                    bits,
                    group_size,
                    symmetric: false,
                    desc_act: false,
                    gptq_v2: false,
                }))
            }
            "compressed-tensors" => {
                if nvfp4 {
                    if group_size != 16 {
                        return Err(W4a16Error::Unsupported(format!(
                            "nvfp4-pack-quantized group_size {group_size} (only 16: \
                             the marlin QUANT_CONFIG class)"
                        )));
                    }
                    return Ok(Some(Self {
                        format: W4a16Format::Nvfp4,
                        bits: 4,
                        group_size: 16,
                        symmetric: true,
                        desc_act: false,
                        gptq_v2: true,
                    }));
                }
                Err(W4a16Error::Unsupported(
                    "compressed-tensors W4A16 (non-nvfp4) is recognized but not wired: \
                     no census checkpoint validated (llama.cpp dequant_packed is the \
                     wiring target); tracked on tempura#57"
                        .into(),
                ))
            }
            other => Err(W4a16Error::Unsupported(format!(
                "quant_method {other:?} is not a W4A16 format"
            ))),
        }
    }

    /// The [`crate::config::QuantConfig`] summary (the QuantFormat::Gptq /
    /// Awq producers that were dead scaffolding before this round).
    pub fn quant_config(&self) -> crate::config::QuantConfig {
        crate::config::QuantConfig {
            format: match self.format {
                W4a16Format::Gptq => crate::config::QuantFormat::Gptq,
                W4a16Format::Awq | W4a16Format::CompressedTensors | W4a16Format::Nvfp4 => {
                    crate::config::QuantFormat::Awq
                }
            },
            bits: self.bits,
            group_size: if self.group_size < 0 {
                0
            } else {
                self.group_size as usize
            },
            symmetric: self.symmetric,
        }
    }

    fn n_groups(&self, k: usize) -> usize {
        if self.group_size < 0 {
            1
        } else {
            k.div_ceil(self.group_size as usize)
        }
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    tempura_kernels::ggml::helpers::f16_to_f32(bits)
}

/// Round an f32 to F16 precision (RNE) and widen back -- the single-rounded
/// product semantic of a native-F16 checkpoint. F16 mantissa products are
/// exact in F32 (11+11 significant bits < 24), so `f32_mul -> f16_round`
/// equals a fused F16 multiply bit-for-bit.
fn round_via_f16(x: f32) -> f32 {
    f16_to_f32(tempura_kernels::ggml::helpers::f32_to_f16(x))
}

/// GPTQ nibble unpack: K-packed `qweight[i/pf][j]`, slot `i%pf`, low
/// nibble first (llama.cpp `wf = [0, 4, ..., 28]` shifts).
#[inline]
pub fn gptq_unpack(word: u32, slot: usize) -> u8 {
    ((word >> (slot * 4)) & 0xF) as u8
}

/// Dequantize one GPTQ tensor to HF [n, k] row-major f32.
///
/// - `qweight`: [k/pf][n] LE u32 words
/// - `scales`: [n_groups][n] LE f16 bits
/// - `qzeros`: [n_groups][n/pf] LE u32 words (N-packed, low nibble first)
/// - `g_idx`: [k] group ids (validated == i/group for the static-ordering
///   class when `static_order` -- the fail-closed form of desc_act=False)
///
/// Bit-exact vs llama.cpp `dequant_gptq`: integer (q - z), exact in f32,
/// times `scales.float()`, one f32 multiply per element.
pub fn gptq_dequant_f32(
    qweight: &[u32],
    scales: &[u16],
    qzeros: &[u32],
    g_idx: &[i32],
    n: usize,
    k: usize,
    cfg: &W4a16Config,
    out: &mut [f32],
) -> Result<(), W4a16Error> {
    let pf = PACK_FACTOR_4BIT;
    let reason = |r: String| W4a16Error::Tensor {
        name: "gptq_dequant".into(),
        reason: r,
    };
    if !k.is_multiple_of(pf) || !n.is_multiple_of(pf) {
        return Err(reason(format!(
            "k={k} and n={n} must be multiples of the pack factor {pf}"
        )));
    }
    let n_groups = cfg.n_groups(k);
    if qweight.len() != (k / pf) * n {
        return Err(reason(format!(
            "qweight len {} != (k/{pf})*n = {}",
            qweight.len(),
            (k / pf) * n
        )));
    }
    if scales.len() != n_groups * n {
        return Err(reason(format!(
            "scales len {} != n_groups*n = {n_groups}*{n}",
            scales.len()
        )));
    }
    if qzeros.len() != n_groups * (n / pf) {
        return Err(reason(format!(
            "qzeros len {} != n_groups*(n/{pf}) = {n_groups}*{}",
            qzeros.len(),
            n / pf
        )));
    }
    if g_idx.len() != k {
        return Err(reason(format!("g_idx len {} != k = {k}", g_idx.len())));
    }
    if out.len() != n * k {
        return Err(reason(format!("out len {} != n*k = {n}*{k}", out.len())));
    }
    let z_bias: i32 = if cfg.gptq_v2 { 0 } else { 1 };

    for i in 0..k {
        let g = g_idx[i];
        if g < 0 || g as usize >= n_groups {
            return Err(reason(format!(
                "g_idx[{i}]={g} outside group count {n_groups}"
            )));
        }
        if !cfg.desc_act && cfg.group_size > 0 {
            // Static activation ordering: the only legal mapping is
            // i/group -- anything else is a desc_act checkpoint or a
            // corrupt file; fail closed either way.
            if g as usize != i / cfg.group_size as usize {
                return Err(reason(format!(
                    "g_idx[{i}]={g} violates static ordering (expected {})",
                    i / cfg.group_size as usize
                )));
            }
        }
        let qw_row = &qweight[(i / pf) * n..(i / pf) * n + n];
        let sc_row = &scales[g as usize * n..g as usize * n + n];
        let qz_row = &qzeros[g as usize * (n / pf)..g as usize * (n / pf) + n / pf];
        let slot = i % pf;
        for j in 0..n {
            let q = gptq_unpack(qw_row[j], slot) as i32;
            let z_raw = gptq_unpack(qz_row[j / pf], j % pf) as i32;
            let z = z_raw + z_bias;
            // llama.cpp: scales[g_idx].float() * (weight - zeros).float()
            let s = f16_to_f32(sc_row[j]);
            out[j * k + i] = s * ((q - z) as f32);
        }
    }
    Ok(())
}

/// AWQ logical-slot nibble unpack: physical nibble
/// `AWQ_NIBBLE_ORDER[slot]` within the word (vLLM awq_triton.py).
#[inline]
pub fn awq_unpack(word: u32, slot: usize) -> u8 {
    ((word >> (AWQ_NIBBLE_ORDER[slot] * 4)) & 0xF) as u8
}

/// Dequantize one AWQ tensor to HF [n, k] row-major f32.
///
/// - `qweight`: [k][n/pf] LE u32 words (N-packed, AWQ interleave)
/// - `scales`: [n_groups][n] LE f16 bits
/// - `qzeros`: [n_groups][n/pf] LE u32 words (same interleave, no bias)
///
/// Arithmetic at the checkpoint's native F16 precision (single-rounded
/// product), matching AutoAWQ/vLLM's f16 dequant class.
pub fn awq_dequant_f32(
    qweight: &[u32],
    scales: &[u16],
    qzeros: &[u32],
    n: usize,
    k: usize,
    cfg: &W4a16Config,
    out: &mut [f32],
) -> Result<(), W4a16Error> {
    let pf = PACK_FACTOR_4BIT;
    let reason = |r: String| W4a16Error::Tensor {
        name: "awq_dequant".into(),
        reason: r,
    };
    if !n.is_multiple_of(pf) {
        return Err(reason(format!(
            "n={n} must be a multiple of the pack factor {pf}"
        )));
    }
    let n_groups = cfg.n_groups(k);
    if qweight.len() != k * (n / pf) {
        return Err(reason(format!(
            "qweight len {} != k*(n/{pf}) = {k}*{}",
            qweight.len(),
            n / pf
        )));
    }
    if scales.len() != n_groups * n {
        return Err(reason(format!(
            "scales len {} != n_groups*n = {n_groups}*{n}",
            scales.len()
        )));
    }
    if qzeros.len() != n_groups * (n / pf) {
        return Err(reason(format!(
            "qzeros len {} != n_groups*(n/{pf}) = {n_groups}*{}",
            qzeros.len(),
            n / pf
        )));
    }
    if out.len() != n * k {
        return Err(reason(format!("out len {} != n*k = {n}*{k}", out.len())));
    }
    let g = if cfg.group_size < 0 {
        1usize
    } else {
        cfg.group_size as usize
    };

    for i in 0..k {
        // Per-channel (-1): ONE group per output channel -- grp is always
        // 0 (found by the w4a16_awq_roundtrip Kani shard: grp=i/g with
        // g=1 indexed scales beyond the single group row).
        let grp = if cfg.group_size < 0 { 0 } else { i / g };
        let qw_row = &qweight[i * (n / pf)..i * (n / pf) + n / pf];
        let sc_row = &scales[grp * n..grp * n + n];
        let qz_row = &qzeros[grp * (n / pf)..grp * (n / pf) + n / pf];
        for j in 0..n {
            let slot = j % pf;
            let q = awq_unpack(qw_row[j / pf], slot) as i32;
            let z = awq_unpack(qz_row[j / pf], slot) as i32;
            let s = f16_to_f32(sc_row[j]);
            out[j * k + i] = round_via_f16(s * ((q - z) as f32));
        }
    }
    Ok(())
}

/// One packed-tensor group from a single safetensors shard (owned: shard
/// bytes are fully read; clones are bounded by the group's own size).
#[derive(Default, Debug)]
pub struct PackedTensor {
    pub qweight: Vec<u8>,
    pub qzeros: Vec<u8>,
    pub scales: Vec<u8>,
    pub g_idx: Option<Vec<u8>>,
    pub qweight_shape: Vec<usize>,
    pub scales_shape: Vec<usize>,
}

/// Read a u32 word slice from raw LE bytes.
pub fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Read an f16-bits slice from raw LE bytes.
pub fn f16_bits(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn f32_from(view: &safetensors::tensor::TensorView) -> Result<Vec<f32>, W4a16Error> {
    let data = view.data();
    let reason = |r: String| W4a16Error::Tensor {
        name: String::new(),
        reason: r,
    };
    Ok(match view.dtype() {
        safetensors::Dtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        safetensors::Dtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        safetensors::Dtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        dt => {
            return Err(reason(format!(
                "passthrough tensor with dtype {dt:?} (expected F32/F16/BF16)"
            )))
        }
    })
}

/// Dequantize one packed group into its `.weight` f32 tensor (HF [n, k]).
fn dequant_packed(
    stem: &str,
    pt: &PackedTensor,
    cfg: &W4a16Config,
) -> Result<Vec<f32>, W4a16Error> {
    let pf = PACK_FACTOR_4BIT;
    let terr = |reason: String| W4a16Error::Tensor {
        name: format!("{stem}.weight"),
        reason,
    };
    if pt.qweight_shape.len() != 2 || pt.scales_shape.len() != 2 {
        return Err(terr("qweight/scales must be 2-D".into()));
    }
    let qw_words = words(&pt.qweight);
    let sc_bits = f16_bits(&pt.scales);
    let qz_words = words(&pt.qzeros);
    let g_idx_words: Option<Vec<i32>> = pt.g_idx.as_ref().map(|b| {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    });
    match cfg.format {
        W4a16Format::Gptq => {
            // qweight [k/pf, n] -> derive k, n from the TENSOR
            let k = pt.qweight_shape[0] * pf;
            let n = pt.qweight_shape[1];
            let g_idx = g_idx_words.ok_or_else(|| {
                terr(
                    "g_idx absent (required for GPTQ groups; per-channel \
                      checkpoints must still carry an all-zero g_idx)"
                        .into(),
                )
            })?;
            // cross-check the scales shape against the derived k
            let n_groups = cfg.n_groups(k);
            if pt.scales_shape != [n_groups, n] {
                return Err(terr(format!(
                    "scales shape {:?} != [{n_groups}, {n}] derived from qweight",
                    pt.scales_shape
                )));
            }
            let mut out = vec![0f32; n * k];
            gptq_dequant_f32(&qw_words, &sc_bits, &qz_words, &g_idx, n, k, cfg, &mut out)?;
            Ok(out)
        }
        W4a16Format::Awq => {
            // qweight [k, n/pf] -> derive k, n from the TENSOR
            let k = pt.qweight_shape[0];
            let n = pt.qweight_shape[1] * pf;
            let n_groups = cfg.n_groups(k);
            if pt.scales_shape != [n_groups, n] {
                return Err(terr(format!(
                    "scales shape {:?} != [{n_groups}, {n}] derived from qweight",
                    pt.scales_shape
                )));
            }
            if g_idx_words.is_some() {
                return Err(terr("AWQ checkpoints carry no g_idx".into()));
            }
            let mut out = vec![0f32; n * k];
            awq_dequant_f32(&qw_words, &sc_bits, &qz_words, n, k, cfg, &mut out)?;
            Ok(out)
        }
        W4a16Format::CompressedTensors => Err(terr(
            "compressed-tensors dequant is not wired (fail closed)".into(),
        )),
        W4a16Format::Nvfp4 => {
            // weight_packed [n, k/2] -> derive k, n from the TENSOR
            let n = pt.qweight_shape[0];
            let k = pt.qweight_shape[1] * 2;
            if pt.scales_shape != [n, k / 16] {
                return Err(terr(format!(
                    "weight_scale shape {:?} != [{n}, {}] derived from weight_packed",
                    pt.scales_shape,
                    k / 16
                )));
            }
            let mut out = vec![0f32; n * k];
            nvfp4_dequant_f32(&pt.qweight, &pt.scales, pt, n, k, cfg, &mut out)?;
            Ok(out)
        }
    }
}

/// Dequantize one NVFP4 tensor to HF [n, k] row-major f32:
/// w[j][i] = e2m1(nibble) * e4m3(scale[j][i/16]) * global_scale.
/// The e2m1 nibble layout: byte j*(k/2) + i/2, low nibble = even i
/// (the pair order the marlin repack consumes via the int32 T-view).
pub fn nvfp4_dequant_f32(
    packed: &[u8],
    scales: &[u8],
    pt: &PackedTensor,
    n: usize,
    k: usize,
    cfg: &W4a16Config,
    out: &mut [f32],
) -> Result<(), W4a16Error> {
    let reason = |r: String| W4a16Error::Tensor {
        name: "nvfp4_dequant".into(),
        reason: r,
    };
    let g = cfg.group_size as usize;
    if g != 16 {
        return Err(reason(format!("nvfp4 group_size {g} != 16")));
    }
    if packed.len() != n * (k / 2) || scales.len() != n * (k / g) {
        return Err(reason(format!(
            "shapes: packed {} != {}x{}/2, scales {} != {}x{}/16",
            packed.len(),
            n,
            k,
            scales.len(),
            n,
            k
        )));
    }
    // llm-compressor's compressed-tensors convention: weight_global_scale
    // is the DIVISOR (w = e2m1 * e4m3 / gs, gs ~ 448/amax-class); the
    // modelopt-style checkpoints carry the multiplier (the vLLM test
    // convention). The magnitude names the class: gs >> 1 => divisor.
    let gs_raw = pt
        .g_idx
        .as_ref()
        .and_then(|b| b.chunks_exact(4).next())
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .unwrap_or(1.0);
    let gs = if gs_raw > 1.0 { 1.0 / gs_raw } else { gs_raw };
    let e2m1 = |nib: u8| -> f32 {
        let sign = if nib & 8 != 0 { -1.0f32 } else { 1.0 };
        let e = (nib >> 1) & 3;
        let m = nib & 1;
        if e == 0 {
            sign * if m != 0 { 0.5 } else { 0.0 }
        } else {
            sign * (1.0 + m as f32 * 0.5) * (2f32.powi(e as i32 - 1))
        }
    };
    for j in 0..n {
        for i in 0..k {
            let byte = packed[j * (k / 2) + i / 2];
            let nib = if i % 2 == 0 { byte & 0xF } else { byte >> 4 };
            let s = crate::marlin_staging::e4m3_to_f32(scales[j * (k / g) + i / g]);
            out[j * k + i] = e2m1(nib) * s * gs;
        }
    }
    Ok(())
}

/// Load every shard of a W4A16 safetensors directory: dequantize packed
/// tensors to f32 under their `.weight` names, convert F16/F32/BF16
/// passthrough tensors (norms, embeddings, biases, lm_head) to f32.
///
/// The packed (checkpoint-form) members of one projection, kept for the
/// GPU marlin path (#57 rung 2b): the native upload consumes these
/// directly -- no host f32 materialization, no requantization.
#[derive(Debug, Clone)]
pub struct W4a16PackedOut {
    /// [k/8, n] LE u32 words (both GPTQ and the AWQ int32 view).
    /// NVFP4: [n, k/2] raw e2m1-pair bytes (the staging T-views them).
    pub qweight: Vec<u8>,
    /// GPTQ: [k/g, n/8] LE u32 words (N-packed, low nibble first).
    /// AWQ: the gemm-interleaved packed form. None for symmetric GPTQ
    /// and NVFP4 (no zero points).
    pub qzeros: Option<Vec<u8>>,
    /// GPTQ/AWQ: [k/g, n] LE f16 bits. NVFP4: [n, k/16] e4m3 bytes.
    pub scales: Vec<u8>,
    /// NVFP4 only: the per-tensor f32 global scale.
    pub global_scale: Option<f32>,
    pub n: usize,
    pub k: usize,
}

/// Read the packed groups of a W4A16 dir WITHOUT dequantizing (the marlin
/// upload path). Shape facts derive from the tensors exactly as
/// [`dequant_dir`]; the same fail-closed rules apply.
pub fn read_packed_dir(
    dir: &Path,
    cfg: &W4a16Config,
) -> Result<std::collections::HashMap<String, W4a16PackedOut>, W4a16Error> {
    use safetensors::SafeTensors;
    let mut out = std::collections::HashMap::new();
    for shard_path in shard_paths(dir)? {
        let bytes = std::fs::read(&shard_path)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| W4a16Error::Malformed(format!("{}: {e}", shard_path.display())))?;
        let mut packed: std::collections::BTreeMap<String, PackedTensor> =
            std::collections::BTreeMap::new();
        let nvfp4 = matches!(cfg.format, W4a16Format::Nvfp4);
        let mut gs_map: std::collections::HashMap<String, f32> = std::collections::HashMap::new();
        for (name, view) in st.tensors() {
            let suffix = name.rsplit('.').next().unwrap_or("");
            if nvfp4 {
                // nvfp4 members: weight_packed (U8 [n, k/2]),
                // weight_scale (F8_E4M3 [n, k/16]), weight_global_scale
                // (F32 [1]); the group stem drops the weight_ prefix.
                let stem = match suffix {
                    "weight_packed" | "weight_scale" | "weight_global_scale" => {
                        name[..name.len() - suffix.len() - 1].to_string()
                    }
                    _ => continue,
                };
                let entry = packed.entry(stem.clone()).or_default();
                let data = view.data().to_vec();
                let shape = view.shape().to_vec();
                match (suffix, view.dtype()) {
                    ("weight_packed", safetensors::Dtype::U8) => {
                        entry.qweight = data;
                        entry.qweight_shape = shape;
                    }
                    ("weight_scale", safetensors::Dtype::F8_E4M3) => {
                        entry.scales = data;
                        entry.scales_shape = shape;
                    }
                    ("weight_global_scale", safetensors::Dtype::F32) => {
                        let gs = f32::from_le_bytes(
                            data.chunks_exact(4).next().unwrap().try_into().unwrap(),
                        );
                        gs_map.insert(stem, gs);
                    }
                    (s, dt) => {
                        return Err(W4a16Error::Tensor {
                            name: name.clone(),
                            reason: format!(
                                "nvfp4 {s} with dtype {dt:?} (expected U8/F8_E4M3/F32)"
                            ),
                        });
                    }
                }
                continue;
            }
            if !matches!(suffix, "qweight" | "qzeros" | "scales") {
                continue;
            }
            let stem = name[..name.len() - suffix.len() - 1].to_string();
            let entry = packed.entry(stem).or_default();
            let data = view.data().to_vec();
            let shape = view.shape().to_vec();
            match (suffix, view.dtype()) {
                ("qweight", safetensors::Dtype::I32) => {
                    entry.qweight = data;
                    entry.qweight_shape = shape;
                }
                ("qzeros", safetensors::Dtype::I32) => entry.qzeros = data,
                ("scales", safetensors::Dtype::F16) => {
                    entry.scales = data;
                    entry.scales_shape = shape;
                }
                (s, dt) => {
                    return Err(W4a16Error::Tensor {
                        name: name.clone(),
                        reason: format!("{s} with dtype {dt:?} (expected I32/I32/F16)"),
                    });
                }
            }
        }
        for (stem, pt) in &packed {
            if nvfp4 {
                if pt.qweight.is_empty() || pt.scales.is_empty() {
                    return Err(W4a16Error::Tensor {
                        name: format!("{stem}.weight"),
                        reason: "nvfp4 group missing weight_packed/weight_scale".into(),
                    });
                }
                if pt.qweight_shape.len() != 2 || pt.scales_shape.len() != 2 {
                    return Err(W4a16Error::Tensor {
                        name: format!("{stem}.weight"),
                        reason: "nvfp4 weight_packed/weight_scale rank != 2".into(),
                    });
                }
                // [n, k/2] and [n, k/16] -- n-major, unlike GPTQ
                let n = pt.qweight_shape[0];
                let k = pt.qweight_shape[1] * 2;
                if pt.scales_shape[0] != n || pt.scales_shape[1] * 16 != k {
                    return Err(W4a16Error::Tensor {
                        name: format!("{stem}.weight"),
                        reason: format!(
                            "nvfp4 shapes [{n}, {}] vs [{}, {}] disagree",
                            pt.qweight_shape[1], pt.scales_shape[0], pt.scales_shape[1]
                        ),
                    });
                }
                out.insert(
                    format!("{stem}.weight"),
                    W4a16PackedOut {
                        qweight: pt.qweight.clone(),
                        qzeros: None,
                        scales: pt.scales.clone(),
                        global_scale: gs_map.get(stem).copied(),
                        n,
                        k,
                    },
                );
                continue;
            }
            if pt.qweight.is_empty() || pt.scales.is_empty() {
                return Err(W4a16Error::Tensor {
                    name: format!("{stem}.weight"),
                    reason: "packed group missing qweight/scales".into(),
                });
            }
            if pt.qweight_shape.len() != 2 {
                return Err(W4a16Error::Tensor {
                    name: format!("{stem}.weight"),
                    reason: format!("qweight rank {} != 2", pt.qweight_shape.len()),
                });
            }
            let k = pt.qweight_shape[0] * PACK_FACTOR_4BIT;
            let n = pt.qweight_shape[1];
            let has_zp = !pt.qzeros.is_empty();
            if !matches!(cfg.format, W4a16Format::Gptq) && !has_zp {
                return Err(W4a16Error::Tensor {
                    name: format!("{stem}.weight"),
                    reason: "asymmetric format missing qzeros".into(),
                });
            }
            out.insert(
                format!("{stem}.weight"),
                W4a16PackedOut {
                    qweight: pt.qweight.clone(),
                    qzeros: if has_zp {
                        Some(pt.qzeros.clone())
                    } else {
                        None
                    },
                    scales: pt.scales.clone(),
                    global_scale: None,
                    n,
                    k,
                },
            );
        }
    }
    Ok(out)
}

fn shard_paths(dir: &Path) -> Result<Vec<std::path::PathBuf>, W4a16Error> {
    let mut shard_paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
        .collect();
    shard_paths.sort();
    if shard_paths.is_empty() {
        return Err(W4a16Error::Malformed("no .safetensors files".into()));
    }
    Ok(shard_paths)
}

/// Shape facts are derived from the TENSORS, never the config (the
/// round-27 shard-geometry rule). Packed groups missing a member or
/// carrying a member of an unexpected dtype fail closed.
pub fn dequant_dir(dir: &Path, cfg: &W4a16Config) -> Result<Vec<(String, Vec<f32>)>, W4a16Error> {
    use safetensors::SafeTensors;

    let mut shard_paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
        .collect();
    shard_paths.sort();
    if shard_paths.is_empty() {
        return Err(W4a16Error::Malformed("no .safetensors files".into()));
    }

    let mut out: Vec<(String, Vec<f32>)> = Vec::new();
    for shard_path in &shard_paths {
        let bytes = std::fs::read(shard_path)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| W4a16Error::Malformed(format!("{}: {e}", shard_path.display())))?;
        // Group the packed members by stem first (a group's members ride
        // the same shard by construction; a split group is malformed).
        let mut packed: std::collections::BTreeMap<String, PackedTensor> =
            std::collections::BTreeMap::new();
        let mut passthrough: Vec<(String, safetensors::tensor::TensorView)> = Vec::new();
        let nvfp4 = matches!(cfg.format, W4a16Format::Nvfp4);
        for (name, view) in st.tensors() {
            let dtype = view.dtype();
            let suffix = name.rsplit('.').next().unwrap_or("");
            if nvfp4 {
                let stem = match suffix {
                    "weight_packed" | "weight_scale" | "weight_global_scale" => {
                        name[..name.len() - suffix.len() - 1].to_string()
                    }
                    _ => {
                        passthrough.push((name, view));
                        continue;
                    }
                };
                let entry = packed.entry(stem).or_default();
                let data = view.data().to_vec();
                let shape = view.shape().to_vec();
                match suffix {
                    "weight_packed" => {
                        entry.qweight = data;
                        entry.qweight_shape = shape;
                    }
                    "weight_scale" => {
                        entry.scales = data;
                        entry.scales_shape = shape;
                    }
                    "weight_global_scale" => {
                        // stashed for nvfp4_dequant_f32 (the PackedTensor's
                        // g_idx field carries the f32 bits; no GPTQ g_idx
                        // exists in this format)
                        entry.g_idx = Some(data);
                    }
                    _ => unreachable!(),
                }
                continue;
            }
            let is_packed = matches!(suffix, "qweight" | "qzeros" | "scales" | "g_idx");
            if !is_packed {
                passthrough.push((name, view));
                continue;
            }
            let stem = name[..name.len() - suffix.len() - 1].to_string();
            let entry = packed.entry(stem).or_default();
            let data = view.data().to_vec();
            let shape = view.shape().to_vec();
            match (suffix, dtype) {
                ("qweight", safetensors::Dtype::I32) => {
                    entry.qweight = data;
                    entry.qweight_shape = shape;
                }
                ("qzeros", safetensors::Dtype::I32) => entry.qzeros = data,
                ("scales", safetensors::Dtype::F16) => {
                    entry.scales = data;
                    entry.scales_shape = shape;
                }
                ("g_idx", safetensors::Dtype::I32) => entry.g_idx = Some(data),
                (s, dt) => {
                    return Err(W4a16Error::Tensor {
                        name: name.clone(),
                        reason: format!("{s} with dtype {dt:?} (expected I32/I32/F16/I32)"),
                    });
                }
            }
        }
        for (stem, pt) in &packed {
            let nvfp4 = matches!(cfg.format, W4a16Format::Nvfp4);
            if pt.qweight.is_empty() || pt.scales.is_empty() {
                return Err(W4a16Error::Tensor {
                    name: format!("{stem}.weight"),
                    reason: "packed group missing qweight/scales".into(),
                });
            }
            if !nvfp4 && pt.qzeros.is_empty() {
                return Err(W4a16Error::Tensor {
                    name: format!("{stem}.weight"),
                    reason: "packed group missing qzeros".into(),
                });
            }
            out.push((format!("{stem}.weight"), dequant_packed(stem, pt, cfg)?));
        }
        for (name, view) in passthrough {
            out.push((name, f32_from(&view)?));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_b32(x: f32) -> u16 {
        tempura_kernels::ggml::helpers::f32_to_f16(x)
    }

    fn cfg_gptq(group: i64, v2: bool) -> W4a16Config {
        W4a16Config {
            format: W4a16Format::Gptq,
            bits: 4,
            group_size: group,
            symmetric: true,
            desc_act: false,
            gptq_v2: v2,
        }
    }

    fn cfg_awq(group: i64) -> W4a16Config {
        W4a16Config {
            format: W4a16Format::Awq,
            bits: 4,
            group_size: group,
            symmetric: false,
            desc_act: false,
            gptq_v2: false,
        }
    }

    #[test]
    fn gptq_layout_pin() {
        // k=8, n=8, g=4: two groups along K. qweight[p][j] (p = i/8,
        // here a single row) packs W[.., j]'s k-chunk low-nibble-first;
        // qzeros[g][j/8] packs the group's zero-points along N.
        let n = 8usize;
        let k = 8usize;
        // every column j carries k-codes [0, 1, ..., 7] (nibbles of
        // 0x76543210, low nibble = i%8==0 -- llama.cpp wf shifts).
        let qweight = vec![0x76543210u32; n];
        // scales: [n_groups][n] = [[1.0; 8], [2.0; 8]]
        let one = f16_b32(1.0);
        let two = f16_b32(2.0);
        let scales: Vec<u16> = (0..2)
            .flat_map(|g| (0..n).map(move |_| if g == 0 { one } else { two }))
            .collect();
        // zeros: v1 bias semantics -- stored nibble s means zero = s+1.
        // stored 7 -> zero 8 (the symmetric mid-point, the Qwen census case).
        let qzeros = vec![0x77777777u32; 2];
        let g_idx: Vec<i32> = (0..k).map(|i| (i / 4) as i32).collect();
        let mut out = vec![0f32; n * k];
        gptq_dequant_f32(
            &qweight,
            &scales,
            &qzeros,
            &g_idx,
            n,
            k,
            &cfg_gptq(4, false),
            &mut out,
        )
        .unwrap();
        // out[j][i] = s(group(i)) * (q(i) - 8) with q(i) = i:
        // i<4 -> 1.0*(i-8); i>=4 -> 2.0*(i-8)
        for j in 0..n {
            for i in 0..k {
                let s = if i < 4 { 1.0 } else { 2.0 };
                assert_eq!(out[j * k + i], s * (i as f32 - 8.0));
            }
        }
    }

    #[test]
    fn awq_per_channel_pin() {
        // group_size=-1: ONE group row; every k element reads scales[0]
        // (the Kani roundtrip shard caught grp=i/1 indexing past it).
        let n = 8usize;
        let k = 16usize;
        let qweight = vec![0x11111111u32; k * (n / 8)];
        let _one = f16_b32(1.0);
        let two = f16_b32(2.0);
        let scales = vec![two; n]; // [1][n], all 2.0
        let qzeros = vec![0x11111111u32; n / 8];
        let mut out = vec![0f32; n * k];
        awq_dequant_f32(&qweight, &scales, &qzeros, n, k, &cfg_awq(-1), &mut out).unwrap();
        // every nibble=1, zero=1 -> w = (1-1)*2 = 0
        for v in &out {
            assert_eq!(*v, 0.0);
        }
        // and a nonzero case: nibble 3, zero 1 -> w = (3-1)*2 = 4
        let qweight2 = vec![0x33333333u32; k * (n / 8)];
        let mut out2 = vec![0f32; n * k];
        awq_dequant_f32(&qweight2, &scales, &qzeros, n, k, &cfg_awq(-1), &mut out2).unwrap();
        for v in &out2 {
            assert_eq!(*v, 4.0);
        }
    }

    #[test]
    fn gptq_v2_drops_the_bias() {
        let n = 8usize;
        let k = 8usize;
        let qweight = vec![0x00000000u32; n];
        let one = f16_b32(1.0);
        let scales = vec![one; 8];
        let qzeros = vec![0x00000000u32; 1];
        let g_idx: Vec<i32> = vec![0; k];
        let mut out = vec![0f32; n * k];
        gptq_dequant_f32(
            &qweight,
            &scales,
            &qzeros,
            &g_idx,
            n,
            k,
            &cfg_gptq(-1, false),
            &mut out,
        )
        .unwrap();
        // v1: stored 0 -> zero 1 -> w = (0-1)*1 = -1
        assert_eq!(out[0], -1.0);
        let mut out2 = vec![0f32; n * k];
        gptq_dequant_f32(
            &qweight,
            &scales,
            &qzeros,
            &g_idx,
            n,
            k,
            &cfg_gptq(-1, true),
            &mut out2,
        )
        .unwrap();
        // v2: stored 0 -> zero 0 -> w = 0
        assert_eq!(out2[0], 0.0);
    }

    #[test]
    fn gptq_static_ordering_violation_fails_closed() {
        let n = 8usize;
        let k = 8usize;
        let qweight = vec![0u32; (k / 8) * n];
        let scales = vec![f16_b32(1.0); 16];
        let qzeros = vec![0u32; 2];
        // desc_act permutation in a static-ordering checkpoint -> error
        let g_idx: Vec<i32> = vec![1, 0, 0, 0, 0, 0, 0, 0];
        let mut out = vec![0f32; n * k];
        let err = gptq_dequant_f32(
            &qweight,
            &scales,
            &qzeros,
            &g_idx,
            n,
            k,
            &cfg_gptq(4, false),
            &mut out,
        )
        .unwrap_err();
        assert!(err.to_string().contains("static ordering"));
    }

    #[test]
    fn awq_layout_pin() {
        // k=2, n=8, g=2. AWQ qweight [k][n/8]: word i packs row i's 8
        // columns with the interleave: physical nibble p of word 0 holds
        // logical slot [0,2,4,6,1,3,5,7][p].
        let n = 8usize;
        let k = 2usize;
        // logical slots: [0, 1, 2, 3, 4, 5, 6, 7] -> physical nibbles [0,4,1,5,2,6,3,7]
        let mut word = 0u32;
        for (slot, val) in [1u32, 2, 3, 4, 5, 6, 7, 8].iter().enumerate() {
            word |= val << (AWQ_NIBBLE_ORDER[slot] * 4);
        }
        let qweight = vec![word, word];
        let one = f16_b32(1.0);
        let scales = vec![one; n];
        // zeros: raw nibble (no bias) = 1 for all slots
        let mut zw = 0u32;
        for slot in 0..8 {
            zw |= 1u32 << (AWQ_NIBBLE_ORDER[slot] * 4);
        }
        let qzeros = vec![zw];
        let mut out = vec![0f32; n * k];
        awq_dequant_f32(&qweight, &scales, &qzeros, n, k, &cfg_awq(2), &mut out).unwrap();
        for j in 0..n {
            // logical slot value = (j+1), zero 1 -> w = j
            assert_eq!(out[j * k], j as f32);
            assert_eq!(out[j * k + 1], j as f32);
        }
    }

    #[test]
    fn gptq_roundtrip_random() {
        // quantize -> dequant roundtrip: q must survive the packing exactly.
        use rand::Rng;
        let mut rng = rand::rng();
        let n = 32usize;
        let k = 64usize;
        let g = 32i64;
        let n_groups = k / g as usize;
        let mut qweight = vec![0u32; (k / 8) * n];
        let mut qzeros = vec![0u32; n_groups * (n / 8)];
        let scales: Vec<u16> = (0..n_groups * n)
            .map(|_| f16_b32(rng.random_range(0.001..0.05)))
            .collect();
        let mut w_q = vec![0u8; n * k]; // quantized codes in [0, 15]
                                        // zero-points are per (group, column) -- one value per
                                        // (grp, j), packed into qzeros[grp][j/8] at slot j%8.
        let mut w_z = vec![0u8; n_groups * n];
        for grp in 0..n_groups {
            for j in 0..n {
                w_z[grp * n + j] = rng.random_range(0..=7);
                qzeros[grp * (n / 8) + j / 8] |= (w_z[grp * n + j] as u32) << ((j % 8) * 4);
            }
        }
        for j in 0..n {
            for i in 0..k {
                let _grp = i / g as usize;
                let q: u8 = rng.random_range(0..=15);
                w_q[j * k + i] = q;
                qweight[(i / 8) * n + j] |= (q as u32) << ((i % 8) * 4);
            }
        }
        let g_idx: Vec<i32> = (0..k).map(|i| (i / g as usize) as i32).collect();
        let mut out = vec![0f32; n * k];
        gptq_dequant_f32(
            &qweight,
            &scales,
            &qzeros,
            &g_idx,
            n,
            k,
            &cfg_gptq(g, false),
            &mut out,
        )
        .unwrap();
        for j in 0..n {
            for i in 0..k {
                let grp = i / g as usize;
                let s = f16_to_f32(scales[grp * n + j]);
                let z = (w_z[grp * n + j] as i32) + 1; // v1 bias
                assert_eq!(out[j * k + i], s * ((w_q[j * k + i] as i32 - z) as f32));
            }
        }
    }

    #[test]
    fn constraint_matrix_fails_closed() {
        let mk = |m: &str| {
            serde_json::json!({
                "quant_method": m,
                "bits": 4,
                "group_size": 128,
                "sym": true,
                "desc_act": false,
            })
        };
        assert!(W4a16Config::from_quantization_config(&mk("gptq"))
            .unwrap()
            .is_some());
        assert!(W4a16Config::from_quantization_config(&mk("awq"))
            .unwrap()
            .is_some());
        // 8-bit rejected
        let mut v = mk("gptq");
        v["bits"] = serde_json::json!(8);
        assert!(W4a16Config::from_quantization_config(&v).is_err());
        // odd group rejected
        let mut v = mk("gptq");
        v["group_size"] = serde_json::json!(48);
        assert!(W4a16Config::from_quantization_config(&v).is_err());
        // desc_act rejected
        let mut v = mk("gptq");
        v["desc_act"] = serde_json::json!(true);
        assert!(W4a16Config::from_quantization_config(&v).is_err());
        // compressed-tensors recognized-but-unwired
        let v = serde_json::json!({
            "quant_method": "compressed-tensors",
            "config": {"weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": true}},
        });
        assert!(W4a16Config::from_quantization_config(&v).is_err());
        // unknown method rejected
        let mut v = mk("gptq");
        v["quant_method"] = serde_json::json!("gguf");
        assert!(W4a16Config::from_quantization_config(&v).is_err());
        // the Qwen census config parses (g128 sym v1)
        let qwen = serde_json::json!({
            "bits": 4, "group_size": 128, "desc_act": false,
            "quant_method": "gptq", "sym": true,
        });
        let c = W4a16Config::from_quantization_config(&qwen)
            .unwrap()
            .unwrap();
        assert_eq!(c.format, W4a16Format::Gptq);
        assert!(!c.gptq_v2);
        assert!(!c.desc_act);
        // the AWQ census config parses (gemm, zero_point)
        let awq = serde_json::json!({
            "bits": 4, "group_size": 128, "quant_method": "awq",
            "version": "gemm", "zero_point": true,
        });
        let c = W4a16Config::from_quantization_config(&awq)
            .unwrap()
            .unwrap();
        assert_eq!(c.format, W4a16Format::Awq);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn cfg_gptq(group: i64) -> W4a16Config {
        W4a16Config {
            format: W4a16Format::Gptq,
            bits: 4,
            group_size: group,
            symmetric: true,
            desc_act: false,
            gptq_v2: false,
        }
    }

    fn cfg_awq(group: i64) -> W4a16Config {
        W4a16Config {
            format: W4a16Format::Awq,
            bits: 4,
            group_size: group,
            symmetric: false,
            desc_act: false,
            gptq_v2: false,
        }
    }

    fn one_f16() -> u16 {
        // f16 bits of 1.0 -- concrete scale: the symbolic surface stays
        // the integer unpack (the Tier-0 packing-roundtrip class).
        0x3C00
    }

    /// GPTQ nibble unpack (llama.cpp wf shifts): any word, any slot, the
    /// extracted code is a 4-bit value.
    #[kani::proof]
    #[kani::unwind(9)]
    fn w4a16_gptq_unpack_bounded() {
        let word: u32 = kani::any();
        let slot: usize = kani::any();
        kani::assume(slot < 8);
        assert!(gptq_unpack(word, slot) <= 15);
    }

    /// AWQ nibble unpack (the [0,4,1,5,2,6,3,7] interleave): any word,
    /// any slot, the extracted code is a 4-bit value.
    #[kani::proof]
    #[kani::unwind(9)]
    fn w4a16_awq_unpack_bounded() {
        let word: u32 = kani::any();
        let slot: usize = kani::any();
        kani::assume(slot < 8);
        assert!(awq_unpack(word, slot) <= 15);
    }

    /// GPTQ dequant, fully symbolic packed words over a concrete shape
    /// (k=16, n=8, g=8, scale=1.0, v1 bias): no panic/OOB and every
    /// output lands in the closed value class [q - z] = [-16, 15].
    #[kani::proof]
    #[kani::unwind(20)]
    fn w4a16_gptq_dequant_bounded() {
        let (n, k) = (8usize, 16usize);
        let mut qweight = Vec::with_capacity((k / 8) * n);
        for _ in 0..(k / 8) * n {
            qweight.push(kani::any());
        }
        let mut qzeros = Vec::with_capacity(2 * (n / 8));
        for _ in 0..2 * (n / 8) {
            qzeros.push(kani::any());
        }
        let g_idx: Vec<i32> = vec![0i32, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        let scales: Vec<u16> = vec![one_f16(); 16];
        let mut out = vec![0f32; n * k];
        gptq_dequant_f32(
            &qweight,
            &scales,
            &qzeros,
            &g_idx,
            n,
            k,
            &cfg_gptq(8),
            &mut out,
        )
        .unwrap();
        // Symbolic-index bound check: one symbolic element covers the
        // whole output (the loop form needs unwind >= n*k -- the
        // round-9 sizing lesson).
        let idx: usize = kani::any();
        kani::assume(idx < n * k);
        assert!(out[idx] >= -16.0 && out[idx] <= 15.0);
    }

    /// The GPTQ packing roundtrip (the Tier-0 shard): a symbolic word
    /// packed at qweight[0][0] dequantizes to exactly the per-slot codes
    /// at out[0][0..8] -- the K-packing index arithmetic and the v1 zero
    /// bias composed over symbolic bits.
    #[kani::proof]
    #[kani::unwind(12)]
    fn w4a16_gptq_roundtrip_bounded() {
        let (n, k) = (8usize, 8usize);
        let word: u32 = kani::any();
        let mut qweight = vec![0u32; n];
        qweight[0] = word;
        let qzeros = vec![0u32; 1];
        let scales = vec![one_f16(); 8];
        let g_idx: Vec<i32> = vec![0; 8];
        let mut out = vec![0f32; n * k];
        gptq_dequant_f32(
            &qweight,
            &scales,
            &qzeros,
            &g_idx,
            n,
            k,
            &cfg_gptq(-1),
            &mut out,
        )
        .unwrap();
        for i in 0..8 {
            let q = ((word >> (i * 4)) & 0xF) as i32;
            let z = 1i32; // stored 0 + the v1 bias
            assert!(out[i] == (q - z) as f32);
        }
    }
}
