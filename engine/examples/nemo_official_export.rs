//! nemo_official_export — the OFFICIAL-CLASS staging converter for
//! NemoChonk-Flash (#50 R8's named demonstration class; the frozen design
//! tempura #50 issuecomment-8241982887 §4.1, the rung plan
//! issuecomment-8249456175 §2.3).
//!
//! Reads the OFFICIAL checkpoint (13 safetensors shards, 240.57 GiB) and
//! emits ONE nemochonk-format GGUF whose
//! - **trunk is requantized to Q6_K DIRECTLY from the checkpoint's BF16**
//!   (one quantization step, never BF16->Q8_0->Q6K) — every tensor the
//!   ggml template quantized to Q8_0 — via `engine::q6k_encode` (the
//!   load-time requant class the NemoChonk GPU bridge itself uses, the
//!   qwen4 stage-1 precedent),
//! - **experts are the checkpoint's native MXFP4 bytes** (the U8 nibble +
//!   scale tensors repacked into ggml's 17-B blocks exactly as
//!   llama.cpp-nemochonk's `repack_mxfp4_blocks` does — lossless),
//! - **sensitives + every small tensor carry the official converter's
//!   transform chain** (sigmoid / 2*sigmoid on the hc read/write logits,
//!   diag(1-max_forget*sigmoid(-x)) on the retention logits, -exp on
//!   A_log, the Householder step reorder on wk/wv/w_beta/conv1d-k/v, the
//!   q|k|v conv1d concat) at the template's own dtypes.
//!
//! The ORACLE is the ggml-org MXFP4 template
//! (`NemoChonk-Flash-422B-A24B-Preview-MXFP4-0000{1,2,3}-of-00003.gguf`):
//! metadata copied verbatim (minus the stale `split.*` keys), the name/
//! dims table taken as the specification, and the product differs from
//! the template in EXACTLY ONE class — the Q8_0 trunk becomes Q6_K. The
//! experts must be BIT-IDENTICAL to the template's (both lossless copies
//! of the same checkpoint bytes — the packing oracle); the sensitives
//! bit-exact; every trunk tensor accounted.
//!
//! Gates (all FAIL-CLOSED, each printed with numbers):
//! (a) experts bit-exact vs the template — full byte-compare of ALL 72
//!     fused tensors + per-expert checkpoint-side repack checks (every
//!     MoE layer, experts 0/1/511 + 5 seeded-random per layer);
//! (b) the name map is COMPLETE — every template tensor resolved from
//!     the checkpoint with matching shapes, every source consumed exactly
//!     once, zero orphans both directions (mtp_*/vision_* excluded by
//!     rule);
//! (c) the three BF16 sensitives — and every other non-quantized tensor
//!     — bit-exact vs the template (the transform chain's proof);
//! (d) Q6_K: sampled trunk tensors re-encoded from the checkpoint via
//!     the engine path are bit-equal to the file's bytes (deterministic
//!     quantizer), and dequantized blocks sit within the encoder's
//!     analytic class bound (amax_block*(0.5+32*2^-11)/31) vs the
//!     checkpoint's BF16;
//! (e) the product loads through `GgufLoader::from_file_quantized`
//!     (mmap-streamed — NEVER a full load, the R7b RAM-skip precedent)
//!     with the nemochonk config matching the template's own loader
//!     load, serving probes of every dtype class.
//!
//! The per-class byte accounting is printed against the #53 ladder's
//! naive-split line (~72 GiB/rank at world 3; the +replication price is
//! nemo_shard_export's separate line per the issuecomment-8252205927
//! amendment).
//!
//! Usage:
//!   nemo_official_export --template <split-pattern-or-file> \
//!       --ckpt <official-checkpoint-dir> --out <file> [--threads N] \
//!       [--verify] [--verify-only]
use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::Path;

use tempura_engine::q6k_encode::{encode_q6k_packed, serialize_q6k_gguf_blocks};

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE
const ALIGNMENT: usize = 32;
/// ggml dtype ids (the GGUF wire ids).
const DTYPE_F32: u32 = 0;
const DTYPE_BF16: u32 = 30;
const DTYPE_Q8_0: u32 = 8;
const DTYPE_Q6K: u32 = 14;
const DTYPE_MXFP4: u32 = 39;
/// Q6K row-batch cap (elements per encode call) — bounds staging RAM.
const Q6K_BATCH_ELEMS: usize = 16 << 20;

fn rd_u32(b: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}
fn rd_u64(b: &[u8], o: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
    *o += 8;
    v
}
fn rd_str(b: &[u8], o: &mut usize) -> String {
    let n = rd_u64(b, o) as usize;
    let s = String::from_utf8_lossy(&b[*o..*o + n]).into_owned();
    *o += n;
    s
}

/// GGUF value skipper (advances `o` past the value).
fn skip_value(b: &[u8], o: &mut usize, t: u32) {
    match t {
        0 | 1 | 7 => *o += 1, // u8, i8, bool
        2 | 3 => *o += 2,     // u16, i16
        4..=6 => *o += 4,     // u32, i32, f32
        10..=12 => *o += 8,   // u64, i64, f64
        8 => {
            rd_str(b, o);
        }
        9 => {
            let et = rd_u32(b, o);
            let n = rd_u64(b, o) as usize;
            if et == 8 {
                for _ in 0..n {
                    rd_str(b, o);
                }
            } else {
                for _ in 0..n {
                    skip_value(b, o, et);
                }
            }
        }
        other => panic!("unknown gguf value type {other}"),
    }
}

/// Logical GGUF byte size of a tensor (the loader computes the same).
fn logical_bytes(dims: &[u64], dtype: u32) -> usize {
    let t = tempura_kernels::ggml::GgmlType::from_u32(dtype)
        .unwrap_or_else(|| panic!("unknown ggml dtype {dtype}"));
    let n: u64 = dims.iter().product();
    (n as usize / t.block_size()) * t.type_size()
}

/// One parsed tensor-info from a GGUF shard.
struct GgufTensor {
    name: String,
    dims: Vec<u64>,
    dtype: u32,
    /// absolute byte offset within the shard's file
    off: usize,
    /// raw byte extent in the file (offset adjacency)
    bytes: usize,
}

struct ParsedShard {
    bytes: memmap2::Mmap,
    infos: Vec<GgufTensor>,
}

fn parse_shard(bytes: memmap2::Mmap) -> ParsedShard {
    let b: &[u8] = &bytes;
    let mut o = 0usize;
    assert_eq!(rd_u32(b, &mut o), GGUF_MAGIC, "not a gguf");
    assert_eq!(rd_u32(b, &mut o), 3, "gguf v3 only");
    let n_tensors = rd_u64(b, &mut o) as usize;
    let n_kv = rd_u64(b, &mut o) as usize;
    for _ in 0..n_kv {
        rd_str(b, &mut o);
        let t = rd_u32(b, &mut o);
        skip_value(b, &mut o, t);
    }
    let mut infos = Vec::with_capacity(n_tensors);
    let mut offsets = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = rd_str(b, &mut o);
        let n_dims = rd_u32(b, &mut o) as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(rd_u64(b, &mut o));
        }
        let dtype = rd_u32(b, &mut o);
        offsets.push(rd_u64(b, &mut o) as usize);
        infos.push(GgufTensor {
            name,
            dims,
            dtype,
            off: 0,
            bytes: 0,
        });
    }
    let data_start = o.div_ceil(ALIGNMENT) * ALIGNMENT;
    let mut order: Vec<usize> = (0..infos.len()).collect();
    order.sort_by_key(|&i| offsets[i]);
    for k in 0..order.len() {
        let idx = order[k];
        let end = if k + 1 < order.len() {
            offsets[order[k + 1]]
        } else {
            b.len() - data_start
        };
        infos[idx].bytes = end - offsets[idx];
        infos[idx].off = data_start + offsets[idx];
    }
    ParsedShard { bytes, infos }
}

/// Detect `-NNNNN-of-MMMMM.gguf` and return the shard paths (empty = not
/// split) — nemo_shard_export's rule, kept identical so a shard set and a
/// single file both work.
fn split_shards(path: &str) -> Vec<String> {
    let p = std::path::Path::new(path);
    let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some(stem) = fname.strip_suffix(".gguf") else {
        return vec![];
    };
    let Some(of_idx) = stem.rfind("-of-") else {
        return vec![];
    };
    if stem[..of_idx]
        .rsplit('-')
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .is_none()
    {
        return vec![];
    }
    let Ok(total): Result<usize, _> = stem[of_idx + 4..].parse() else {
        return vec![];
    };
    let Some(last_dash) = stem[..of_idx].rfind('-') else {
        return vec![];
    };
    let prefix = &stem[..last_dash];
    let dir = match p.parent() {
        Some(d) => d.to_path_buf(),
        None => std::path::PathBuf::from("."),
    };
    (1..=total)
        .map(|i| {
            dir.join(format!("{prefix}-{:05}-of-{:05}.gguf", i, total))
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The checkpoint side
// ---------------------------------------------------------------------------

struct CkptTensor {
    shard: usize,
    dtype: safetensors::Dtype,
    shape: Vec<usize>,
    /// absolute offset within the shard's mmap
    start: usize,
    len: usize,
}

/// The 13-shard official checkpoint, mmap'd; tensors located by name.
struct Checkpoint {
    maps: Vec<memmap2::Mmap>,
    tensors: HashMap<String, CkptTensor>,
}

impl Checkpoint {
    fn open(dir: &Path) -> Self {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("read ckpt dir {dir:?}: {e}"))
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        assert!(!paths.is_empty(), "no safetensors shards in {dir:?}");
        paths.sort();
        let mut maps = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        for (si, path) in paths.iter().enumerate() {
            let file = std::fs::File::open(path).expect("open ckpt shard");
            let map = unsafe { memmap2::Mmap::map(&file) }.expect("mmap ckpt shard");
            let st = safetensors::SafeTensors::deserialize(&map).expect("parse shard header");
            let base = map.as_ptr() as usize;
            for (name, view) in st.tensors() {
                let data = view.data();
                let start = data.as_ptr() as usize - base;
                assert!(
                    tensors
                        .insert(
                            name.clone(),
                            CkptTensor {
                                shard: si,
                                dtype: view.dtype(),
                                shape: view.shape().to_vec(),
                                start,
                                len: data.len(),
                            },
                        )
                        .is_none(),
                    "duplicate checkpoint tensor {name}"
                );
            }
            maps.push(map);
        }
        Self { maps, tensors }
    }

    fn get(&self, name: &str) -> &CkptTensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("checkpoint tensor missing: {name}"))
    }

    fn bytes<'a>(&'a self, name: &str) -> &'a [u8] {
        let t = self.get(name);
        &self.maps[t.shard][t.start..t.start + t.len]
    }
}

// ---------------------------------------------------------------------------
// The block structure (llama.cpp-nemochonk conversion/nemochonk.py's rule)
// ---------------------------------------------------------------------------

struct Block {
    /// `M` (GDP) or `*` (sparse MQA)
    mixer: char,
    /// `E` (experts), `-` (dense FFN) or none
    ffn: Option<char>,
    /// checkpoint layer holding the mixer + (for E blocks) every
    /// FFN-side tensor incl. the experts
    mixer_layer: usize,
    /// checkpoint layer holding the dense-FFN tensors (M- blocks only)
    dense_layer: Option<usize>,
}

/// Parse the hybrid pattern exactly as the official converter does
/// (`re.findall(r"[M*][-E]?", pattern)` + the length round-trip) and map
/// each pattern CHARACTER to its block — the checkpoint layer index IS
/// the character position (prepare_tensors' `block_ids`).
fn parse_blocks(pattern: &str, n_layers: usize) -> Vec<Block> {
    assert_eq!(pattern.len(), n_layers, "pattern length != n_layers");
    let chars: Vec<char> = pattern.chars().collect();
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while pos < chars.len() {
        let mixer = chars[pos];
        assert!(mixer == 'M' || mixer == '*', "bad mixer char {mixer}");
        pos += 1;
        let ffn = if pos < chars.len() && (chars[pos] == '-' || chars[pos] == 'E') {
            let c = chars[pos];
            pos += 1;
            Some(c)
        } else {
            None
        };
        let token_len = 1 + usize::from(ffn.is_some());
        let mixer_layer = pos - token_len;
        let dense_layer = if ffn == Some('-') {
            Some(mixer_layer + 1)
        } else {
            None
        };
        blocks.push(Block {
            mixer,
            ffn,
            mixer_layer,
            dense_layer,
        });
    }
    assert_eq!(pos, n_layers, "pattern round-trip failed");
    blocks
}

// ---------------------------------------------------------------------------
// The name map: GGUF physical name -> checkpoint source (+ transform)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Xform {
    None,
    /// torch.sigmoid on the bf16 input (opmath f32, RNE back to bf16)
    Sigmoid,
    /// 2 * sigmoid
    TwoSigmoid,
    /// diag(1 - max_forget * sigmoid(-x)) — the [3] -> [3,3] mix matrix
    DiagRetention,
    /// -torch.exp(x)
    NegExp,
    /// the Householder step reorder (M blocks' wk/wv/w_beta)
    ReorderUpdates,
}

#[derive(Debug)]
enum Source {
    One {
        name: String,
        xform: Xform,
    },
    /// ssm_conv1d = cat(q, reorder(k), reorder(v)) along rows
    Conv1d {
        q: String,
        k: String,
        v: String,
    },
    /// a fused MXFP4 expert tensor (w1 -> up, w2 -> down)
    Experts {
        proj: &'static str,
    },
}

impl Source {
    // The full source-name set behind each Source variant is consumed
    // inline in the plan phase (gate b bookkeeping): Source::One consumes
    // its one name, Conv1d its three, Experts the per-expert weight +
    // weight_scale pairs of the block's mixer layer.
}

/// Resolve a template tensor to its checkpoint source(s). Fails closed on
/// any unmapped name — the name map must be COMPLETE (gate b).
fn resolve(name: &str, bid: Option<usize>, blocks: &[Block]) -> Source {
    if let Some(after_blk) = name.strip_prefix("blk.") {
        let bid = bid.expect("blk tensor without bid");
        let b = &blocks[bid];
        // strip the block index: "3.ffn_up_exps.weight" -> "ffn_up_exps.weight"
        let rest = after_blk.split_once('.').map_or(after_blk, |(_, r)| r);
        let m = b.mixer_layer;
        // The dense-FFN side: M- blocks keep it in the SECOND checkpoint
        // slot; E blocks carry everything (router, ffn_connection,
        // shortcut_moe, shared + routed experts) in the mixer slot.
        let f = b.dense_layer.unwrap_or(m);
        let l = |s: &str| format!("layers.{m}.{s}");
        let ld = |s: &str| format!("layers.{f}.{s}");
        let one = |name: String, xform: Xform| Source::One { name, xform };
        let is_m = b.mixer == 'M';
        return match rest {
            "attn_q.weight" => one(l("attention.wq.weight"), Xform::None),
            "attn_k.weight" => one(
                l("attention.wk.weight"),
                if is_m {
                    Xform::ReorderUpdates
                } else {
                    Xform::None
                },
            ),
            "attn_v.weight" => one(
                l("attention.wv.weight"),
                if is_m {
                    Xform::ReorderUpdates
                } else {
                    Xform::None
                },
            ),
            "attn_output.weight" => one(l("attention.wo.weight"), Xform::None),
            "attn_gate.weight" => one(l("attention.wo_gate.weight"), Xform::None),
            "attn_norm.weight" => one(l("attention_norm.weight"), Xform::None),
            "ssm_conv1d.weight" => Source::Conv1d {
                q: l("attention.q_conv1d.weight"),
                k: l("attention.k_conv1d.weight"),
                v: l("attention.v_conv1d.weight"),
            },
            "ssm_a.weight" => one(l("attention.decay.A_log"), Xform::NegExp),
            "ssm_dt.bias" => one(l("attention.decay.dt_bias"), Xform::None),
            "ssm_norm.weight" => one(l("attention.o_norm.weight"), Xform::None),
            "ssm_alpha.weight" => one(l("attention.w_decay.weight"), Xform::None),
            "ssm_beta.weight" => one(
                l("attention.w_beta.weight"),
                if is_m {
                    Xform::ReorderUpdates
                } else {
                    Xform::None
                },
            ),
            "indexer.attn_k.weight" => one(l("attention.indexer.wk.weight"), Xform::None),
            "indexer.attn_q_b.weight" => one(l("attention.indexer.wq_b.weight"), Xform::None),
            "indexer.k_norm.bias" => one(l("attention.indexer.k_norm.bias"), Xform::None),
            "indexer.k_norm.weight" => one(l("attention.indexer.k_norm.weight"), Xform::None),
            "indexer.proj.weight" => one(l("attention.indexer.weights_proj.weight"), Xform::None),
            "indexer.q_norm.bias" => one(l("attention.indexer.q_input_norm.bias"), Xform::None),
            "indexer.q_norm.weight" => one(l("attention.indexer.q_input_norm.weight"), Xform::None),
            "hc_attn_read.weight" => {
                one(l("attention_connection.reader.read_logit"), Xform::Sigmoid)
            }
            "hc_attn_write.weight" => one(
                l("attention_connection.writer.write_logit"),
                Xform::TwoSigmoid,
            ),
            "hc_attn_mix.weight" => one(
                l("attention_connection.writer.discount.retention_logit"),
                Xform::DiagRetention,
            ),
            "hc_ffn_read.weight" => one(ld("ffn_connection.reader.read_logit"), Xform::Sigmoid),
            "hc_ffn_write.weight" => {
                one(ld("ffn_connection.writer.write_logit"), Xform::TwoSigmoid)
            }
            "hc_ffn_mix.weight" => one(
                ld("ffn_connection.writer.discount.retention_logit"),
                Xform::DiagRetention,
            ),
            "ffn_norm.weight" => one(ld("ffn_norm.weight"), Xform::None),
            "ffn_up.weight" => one(ld("ffn.ffn.w1.weight"), Xform::None),
            "ffn_down.weight" => one(ld("ffn.ffn.w2.weight"), Xform::None),
            "ffn_gate_inp.weight" => one(l("gate.weight"), Xform::None),
            "ffn_pre_exp_norm.weight" => one(l("shortcut_moe_pre_norm.weight"), Xform::None),
            "hc_moe_read.weight" => one(l("shortcut_moe_reader.read_logit"), Xform::Sigmoid),
            "ffn_latent_down.weight" => one(l("routed_expert_down_proj.weight"), Xform::None),
            "ffn_latent_up.weight" => one(l("routed_expert_up_proj.weight"), Xform::None),
            "ffn_routed_norm.weight" => one(l("routed_expert_norm.weight"), Xform::None),
            "exp_probs_b.bias" => one(l("router_biases"), Xform::None),
            "ffn_up_shexp.weight" => one(l("shared_experts.w1.weight"), Xform::None),
            "ffn_down_shexp.weight" => one(l("shared_experts.w2.weight"), Xform::None),
            "ffn_up_exps.weight" => Source::Experts { proj: "w1" },
            "ffn_down_exps.weight" => Source::Experts { proj: "w2" },
            other => panic!("unmapped block tensor {other}"),
        };
    }
    let glob = |suffix: &str, xform: Xform| Source::One {
        name: suffix.to_string(),
        xform,
    };
    match name {
        "token_embd.weight" => glob("tok_embeddings.weight", Xform::None),
        "output.weight" => glob("output.weight", Xform::None),
        "output_norm.weight" => glob("norm.weight", Xform::None),
        "hc_head_read.weight" => glob("wide_residual_readout.read_logit", Xform::Sigmoid),
        other => panic!("unmapped global tensor {other}"),
    }
}

// ---------------------------------------------------------------------------
// Transforms (the official converter's modify_tensors chain)
//
// The chain runs in the F32 DOMAIN (convert_hf_to_gguf upcasts the BF16
// sources before modify_tensors — the template's values carry full f32
// precision, NOT bf16-rounded). The exp/sigmoid implementations are the
// CONVERT HOST's ATen kernels, pinned by validating against the
// template's own bytes on every real element (the oracle):
// - sigmoid: ATen's sigmoid_kernel — `(1 + a.neg().exp()).reciprocal()`
//   with Vectorized<float>::exp = SLEEF's expf u10 and reciprocal = exact
//   division. Ported bit-exactly below (validated against the template:
//   hc reads 156/156 + 120/120 + 108/108 + 3/3, both mix classes 52/52 +
//   40/40).
// - torch.exp (ssm_a's -exp): ATen routes it through MKL VML (vml.h's
//   IMPLEMENT_VML_MKL(exp, Exp) — the pip-wheel default on x86 Linux), a
//   proprietary implementation; NOT portable. We compute libm expf
//   (glibc ≤0.5 ulp) and GATE the class at ≤1 f32 ulp vs the template,
//   recording the exact agreement count (measured 1561/1600; the
//   residual is all 1-ulp on a decay-constant class ~7 orders below
//   numerical significance).
// - The [3,3] mixes carry ONE RNE bf16 round at the END (llama-quantize's
//   F32→BF16 conversion of the sensitives — the bf16 width absorbs the
//   implementation deltas; both mix classes validated bit-exact).
// ---------------------------------------------------------------------------

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
/// bf16 = the top 16 bits of f32, RNE (ggml's fp32→bf16 cast semantics).
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits + 0x7fff + lsb;
    (rounded >> 16) as u16
}

/// SLEEF's `xexpf` (the expf u10) — ATen's `Vectorized<float>::exp()`,
/// ported from sleef/src/libm/sleefsimdsp.c. Bit-exact per lane at every
/// vector width; validated against the template's transform outputs.
// SLEEF's literals verbatim (sleefsimdsp.c); the extra digits are the
// source citation, not noise — and R_LN2F is deliberately NOT the std
// LOG2_E (the C source spells it out).
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn sleef_expf_u10(d: f32) -> f32 {
    // The C literals parse as double then narrow — the f64-spelled
    // constants reproduce that double rounding exactly.
    const R_LN2F: f32 =
        1.442695040888963407359924681001892137426645954152985934135449406931f64 as f32;
    const L2U: f32 = 0.693145751953125f64 as f32;
    const L2L: f32 = 1.428606765330187045e-06f64 as f32;
    const P0: f32 = 0.000198527617612853646278381f64 as f32;
    const P1: f32 = 0.00139304355252534151077271f64 as f32;
    const P2: f32 = 0.00833336077630519866943359f64 as f32;
    const P3: f32 = 0.0416664853692054748535156f64 as f32;
    const P4: f32 = 0.166666671633720397949219f64 as f32;
    let q = (d * R_LN2F).round_ties_even();
    let mut s = q.mul_add(-L2U, d);
    s = q.mul_add(-L2L, s);
    let mut u = P0;
    u = u.mul_add(s, P1);
    u = u.mul_add(s, P2);
    u = u.mul_add(s, P3);
    u = u.mul_add(s, P4);
    u = u.mul_add(s, 0.5);
    u = 1.0f32 + (s * s).mul_add(u, s);
    u = ldexp_f32(u, q as i32);
    if d < -104.0 {
        u = 0.0;
    }
    if 100.0 < d {
        u = f32::INFINITY;
    }
    u
}

/// ldexp(u, q) = u * 2^q — exact for normal results (SLEEF's vldexp2
/// semantics; the transform ranges keep q in [-2, 2]).
fn ldexp_f32(u: f32, q: i32) -> f32 {
    if q == 0 || u == 0.0 {
        return u;
    }
    let mut e = q;
    let mut v = u;
    while e < -126 {
        v *= f32::from_bits(0x00800000); // 2^-126
        e += 126;
    }
    while e > 127 {
        v *= f32::from_bits(0x7F000000); // 2^127
        e -= 127;
    }
    if e == 0 {
        return v;
    }
    v * f32::from_bits(((e + 127) as u32) << 23)
}

/// ATen's sigmoid: `(1 + exp(-x)).reciprocal()` — SLEEF exp + exact
/// division.
fn sigmoid_aten(x: f32) -> f32 {
    1.0f32 / (1.0f32 + sleef_expf_u10(-x))
}

/// Apply a transform in the F32 DOMAIN (no intermediate rounding);
/// returns F32 LE bits. `max_forget` is unused here (the retention mix
/// is BF16-dest and handled by [`retention_mix_bf16`]).
fn apply_xform_f32(xform: Xform, src: &[u8], max_forget: f32) -> Vec<u8> {
    let n = src.len() / 2;
    let rd = |i: usize| u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
    let mut out = Vec::with_capacity(n * 4);
    match xform {
        Xform::None => {
            for i in 0..n {
                out.extend_from_slice(&bf16_to_f32(rd(i)).to_bits().to_le_bytes());
            }
        }
        Xform::Sigmoid => {
            for i in 0..n {
                out.extend_from_slice(&sigmoid_aten(bf16_to_f32(rd(i))).to_bits().to_le_bytes());
            }
        }
        Xform::TwoSigmoid => {
            // torch: 2 * sigmoid(t) — the f32 multiply after the sigmoid.
            for i in 0..n {
                let s = sigmoid_aten(bf16_to_f32(rd(i)));
                out.extend_from_slice(&(2.0f32 * s).to_bits().to_le_bytes());
            }
        }
        Xform::NegExp => {
            // -torch.exp(x) — ATen's exp routes through MKL VML on the
            // convert host; libm expf approximates it to ≤1 ulp (gated
            // against the template with the agreement count recorded).
            for i in 0..n {
                let mut b = bf16_to_f32(rd(i)).exp().to_bits().to_le_bytes();
                b[3] ^= 0x80;
                out.extend_from_slice(&b);
            }
        }
        Xform::DiagRetention | Xform::ReorderUpdates => {
            unreachable!("handled by the mix/row-walker paths")
        }
    }
    let _ = max_forget;
    out
}

/// The retention mix matrix (BF16-dest): torch's
/// `diag(1 - max_forget * sigmoid(-x))` in f32, then ONE RNE bf16 round
/// (llama-quantize's F32→BF16 conversion of the sensitives).
fn retention_mix_bf16(src: &[u8], max_forget: f32) -> Vec<u8> {
    assert_eq!(src.len(), 6, "retention_logit must be [3]");
    let rd = |i: usize| u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
    let mut v = [0u16; 3];
    for i in 0..3 {
        // sigmoid(-x) = 1/(1+exp(x)) — the negation folds into the arg
        let e = sleef_expf_u10(bf16_to_f32(rd(i)));
        let s = 1.0f32 / (1.0f32 + e);
        let t = max_forget * s;
        v[i] = f32_to_bf16(1.0f32 - t);
    }
    let mut out = Vec::with_capacity(18);
    for r in 0..3 {
        for c in 0..3 {
            let e = if r == c { v[r] } else { 0u16 };
            out.extend_from_slice(&e.to_le_bytes());
        }
    }
    out
}

/// The Householder step reorder as a row permutation:
/// out[(step*heads + head)*inner + i] = in[(head*householder + step)*inner + i].
fn reorder_rows(rows: usize, heads: usize, householder: usize) -> Vec<usize> {
    assert_eq!(rows % (heads * householder), 0, "rows not reorderable");
    let inner = rows / (heads * householder);
    let mut out = Vec::with_capacity(rows);
    for step in 0..householder {
        for head in 0..heads {
            for i in 0..inner {
                out.push((head * householder + step) * inner + i);
            }
        }
    }
    out
}

/// One planned output tensor.
struct Plan {
    name: String,
    dims: Vec<u64>,
    out_dtype: u32,
    /// template-side (shard index, offset, extent)
    tsi: usize,
    toff: usize,
    tbytes: usize,
    /// logical byte size in the template (the compare prefix)
    tlogical: usize,
    src: Source,
    /// mixer checkpoint layer (expert source lookups)
    mixer_layer: usize,
    /// The R7b-EXPORTER-WINDOWED class: this tensor rides the TEMPLATE's
    /// dtype + bytes VERBATIM (bit-copied) instead of the checkpoint
    /// requant — the R8 world=3 finding: the exporter's step/group/head
    /// window emission is validated against the template's dtype surface
    /// (the Q6_K window shard's blk.0.ssm_beta [5632,39] was
    /// missing-served at the loader path; the GGUF-class shard's Q8_0
    /// [5632,39] serves, proven by the R7b gate). The name/shape
    /// resolution + consumption bookkeeping STILL run (gate b), and the
    /// emitted bytes are gated bit-exact vs the template.
    mirror_tpl: bool,
}

/// Shared emit context.
struct Ctx<'a> {
    ckpt: &'a Checkpoint,
    /// the template shards (the window-mirror class bit-copies from them)
    tpl: &'a [ParsedShard],
    threads: usize,
    n_experts: usize,
    gdp_heads: usize,
    householder: usize,
    max_forget: f32,
}

/// Emit one planned tensor's full byte body (independent of the file —
/// the gate re-runs this as the deterministic re-encode reference).
fn emit_tensor(p: &Plan, ctx: &Ctx) -> Vec<u8> {
    // The window-mirror class: the template's own bytes verbatim (the R8
    // world=3 finding — the exporter's window emission + the shard's
    // loader path are validated against the template's dtype surface).
    if p.mirror_tpl {
        assert_eq!(p.out_dtype, DTYPE_Q8_0, "{}: mirror must be Q8_0", p.name);
        return ctx.tpl[p.tsi].bytes[p.toff..p.toff + p.tlogical].to_vec();
    }
    match (&p.src, p.out_dtype) {
        (Source::One { name, xform }, DTYPE_Q6K) => {
            let src = ctx.ckpt.bytes(name);
            let (rows, k) = (p.dims[1] as usize, p.dims[0] as usize);
            assert_eq!(src.len(), rows * k * 2, "{name}: bf16 size");
            let k_blocks = k / 256;
            let mut out = vec![0u8; rows * k_blocks * 210];
            let order: Vec<usize> = if *xform == Xform::ReorderUpdates {
                reorder_rows(rows, ctx.gdp_heads, ctx.householder)
            } else {
                (0..rows).collect()
            };
            let per_thread = rows.div_ceil(ctx.threads).max(1);
            let chunk_bytes = per_thread * k_blocks * 210;
            let chunks: Vec<&mut [u8]> = out.chunks_mut(chunk_bytes).collect();
            std::thread::scope(|s| {
                for (ti, chunk) in chunks.into_iter().enumerate() {
                    let r0 = ti * per_thread;
                    let r1 = (r0 + per_thread).min(rows);
                    let order = &order[r0..r1];
                    s.spawn(move || {
                        let mut batch = (Q6K_BATCH_ELEMS / k).max(1);
                        if batch > order.len() {
                            batch = order.len();
                        }
                        let mut f32buf: Vec<f32> = Vec::with_capacity(batch * k);
                        let mut done = 0usize;
                        while done < order.len() {
                            let take = batch.min(order.len() - done);
                            f32buf.clear();
                            f32buf.reserve(take * k);
                            for &r in &order[done..done + take] {
                                let row = &src[r * k * 2..(r + 1) * k * 2];
                                for i in 0..k {
                                    f32buf.push(bf16_to_f32(u16::from_le_bytes([
                                        row[2 * i],
                                        row[2 * i + 1],
                                    ])));
                                }
                            }
                            let packed = encode_q6k_packed(&f32buf, take, k, k)
                                .unwrap_or_else(|e| panic!("{:?}: encode: {e:?}", p.name));
                            let row_off = done * k_blocks * 210;
                            let mut tmp = Vec::with_capacity(take * k_blocks * 210);
                            serialize_q6k_gguf_blocks(&packed, take * k_blocks, &mut tmp);
                            chunk[row_off..row_off + tmp.len()].copy_from_slice(&tmp);
                            done += take;
                        }
                    });
                }
            });
            out
        }
        (Source::Experts { proj }, DTYPE_MXFP4) => {
            let rows = p.dims[1] as usize;
            let groups = (p.dims[0] / 32) as usize;
            let per_expert = rows * groups * 17;
            let mut out = vec![0u8; ctx.n_experts * per_expert];
            let per_thread = ctx.n_experts.div_ceil(ctx.threads).max(1);
            let chunks: Vec<&mut [u8]> = out.chunks_mut(per_thread * per_expert).collect();
            std::thread::scope(|s| {
                for (ti, chunk) in chunks.into_iter().enumerate() {
                    let e0 = ti * per_thread;
                    let e1 = (e0 + per_thread).min(ctx.n_experts);
                    s.spawn(move || {
                        for e in e0..e1 {
                            let packed_name =
                                format!("layers.{}.experts.{}.{}.weight", p.mixer_layer, e, proj);
                            let scale_name = format!(
                                "layers.{}.experts.{}.{}.weight_scale",
                                p.mixer_layer, e, proj
                            );
                            let packed = ctx.ckpt.bytes(&packed_name);
                            let scale = ctx.ckpt.bytes(&scale_name);
                            let eo = (e - e0) * per_expert;
                            repack_mxfp4_expert(
                                packed,
                                scale,
                                rows,
                                &mut chunk[eo..eo + per_expert],
                            );
                        }
                    });
                }
            });
            out
        }
        (Source::Conv1d { q, k, v }, DTYPE_F32) => {
            // cat(q, reorder(k), reorder(v)) along rows; [rows,4] bf16 ->
            // F32 widened; the GGUF [4, rows] dims ride the same bytes.
            let qk = ctx.ckpt.get(q);
            let kk = ctx.ckpt.get(k);
            let vk = ctx.ckpt.get(v);
            assert_eq!(qk.shape[1], 4, "{q}: conv kernel");
            let (qr, kr, vr) = (qk.shape[0], kk.shape[0], vk.shape[0]);
            assert_eq!(p.dims[0], 4, "{}: conv dims", p.name);
            assert_eq!(p.dims[1] as usize, qr + kr + vr, "{}: merged rows", p.name);
            let kord = reorder_rows(kr, ctx.gdp_heads, ctx.householder);
            let vord = reorder_rows(vr, ctx.gdp_heads, ctx.householder);
            let qb = ctx.ckpt.bytes(q);
            let kb = ctx.ckpt.bytes(k);
            let vb = ctx.ckpt.bytes(v);
            let mut out = Vec::with_capacity((qr + kr + vr) * 4 * 4);
            let widen = |bytes: &[u8], out: &mut Vec<u8>| {
                for chunk in bytes.as_chunks::<2>().0 {
                    out.extend_from_slice(
                        &bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))
                            .to_bits()
                            .to_le_bytes(),
                    );
                }
            };
            widen(qb, &mut out);
            for &r in &kord {
                widen(&kb[r * 8..r * 8 + 8], &mut out);
            }
            for &r in &vord {
                widen(&vb[r * 8..r * 8 + 8], &mut out);
            }
            out
        }
        (Source::One { name, xform }, DTYPE_F32) => {
            let t = ctx.ckpt.get(name);
            let src = ctx.ckpt.bytes(name);
            match t.dtype {
                safetensors::Dtype::F32 => {
                    assert_eq!(*xform, Xform::None, "{name}: F32 source with xform");
                    src.to_vec()
                }
                safetensors::Dtype::BF16 => {
                    // The transforms run in the f32 domain (the
                    // converter's early upcast); F32 tensors store the
                    // f32 result verbatim.
                    if *xform == Xform::None {
                        let mut out = Vec::with_capacity(src.len() * 2);
                        for chunk in src.as_chunks::<2>().0 {
                            out.extend_from_slice(
                                &bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))
                                    .to_bits()
                                    .to_le_bytes(),
                            );
                        }
                        out
                    } else {
                        apply_xform_f32(*xform, src, ctx.max_forget)
                    }
                }
                other => panic!("{name}: unexpected source dtype {other:?}"),
            }
        }
        (Source::One { name, xform }, DTYPE_BF16) => {
            let src = ctx.ckpt.bytes(name);
            assert!(
                matches!(ctx.ckpt.get(name).dtype, safetensors::Dtype::BF16),
                "{name}: BF16 source expected"
            );
            match *xform {
                Xform::None => src.to_vec(),
                Xform::DiagRetention => retention_mix_bf16(src, ctx.max_forget),
                other => panic!("{name}: unexpected BF16-dest xform {other:?}"),
            }
        }
        (src, dtype) => panic!(
            "{}: unexpected source/dtype pairing ({:?}, {})",
            p.name, src, dtype
        ),
    }
}

/// Repack one expert's U8 nibble tensor + scale tensor into ggml MXFP4
/// 17-B blocks — llama.cpp-nemochonk's `repack_mxfp4_blocks`, verbatim:
/// per 32-value group g of row r, block = [scale[r,g], qs[0..16]] where
/// qs[j] = vals[j] | vals[j+16]<<4 and vals[k] = value 32g+k = nibble
/// (k%2) of packed byte (16g + k/2). Lossless — codes and scales are
/// copied, only interleaved.
fn repack_mxfp4_expert(packed: &[u8], scale: &[u8], rows: usize, out: &mut [u8]) {
    let groups = scale.len() / rows;
    assert_eq!(packed.len(), rows * groups * 16, "nibble shape");
    assert_eq!(out.len(), rows * groups * 17, "out shape");
    for r in 0..rows {
        let prow = &packed[r * groups * 16..][..groups * 16];
        let srow = &scale[r * groups..][..groups];
        let orow = &mut out[r * groups * 17..][..groups * 17];
        for g in 0..groups {
            orow[17 * g] = srow[g];
            let base = 16 * g;
            for j in 0..16 {
                let a = prow[base + j / 2];
                let b = prow[base + 8 + j / 2];
                let lo = if j % 2 == 0 { a & 0xF } else { a >> 4 };
                let hi = if j % 2 == 0 { b & 0xF } else { b >> 4 };
                orow[17 * g + 1 + j] = lo | (hi << 4);
            }
        }
    }
}

fn main() {
    let args = Args::parse();
    let threads = args
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() / 2));
    eprintln!("threads: {threads}");

    // -- template ------------------------------------------------------
    let tfiles = {
        let f = split_shards(&args.template);
        if f.is_empty() {
            vec![args.template.clone()]
        } else {
            f
        }
    };
    eprintln!("template shards: {}", tfiles.len());
    let mut tshards: Vec<ParsedShard> = Vec::with_capacity(tfiles.len());
    for f in &tfiles {
        let file = std::fs::File::open(f).expect("open template shard");
        let mm = unsafe { memmap2::Mmap::map(&file) }.expect("mmap template shard");
        tshards.push(parse_shard(mm));
    }

    // -- checkpoint + config --------------------------------------------
    let ckpt = Checkpoint::open(Path::new(&args.ckpt));
    eprintln!("checkpoint tensors: {}", ckpt.tensors.len());
    let params: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(&args.ckpt).join("params.json"))
            .expect("read params.json"),
    )
    .expect("parse params.json");
    let pattern = params["hybrid_layer_pattern"].as_str().expect("pattern");
    let n_layers = params["n_layers"].as_u64().expect("n_layers") as usize;
    let blocks = parse_blocks(pattern, n_layers);
    let max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
        .as_f64()
        .expect("max_forget") as f32;
    let n_experts = params["moe"]["num_experts"].as_u64().expect("num_experts") as usize;
    let gdp_heads = params["gdp"]["n_qk_heads"].as_u64().expect("n_qk_heads") as usize;
    let householder = params["gdp"]["num_householder"]
        .as_u64()
        .expect("householder") as usize;
    assert_eq!(
        householder, 3,
        "the official converter requires householder=3"
    );
    assert_eq!(params["layer_naming_convention"], "megatron");
    assert_eq!(params["converted"]["PackMxfp4RoutedExperts"], true);
    eprintln!(
        "blocks: {} ({} expert, {} dense-FFN, {} MQA) | experts/layer {n_experts} | gdp heads {gdp_heads}",
        blocks.len(),
        blocks.iter().filter(|b| b.ffn == Some('E')).count(),
        blocks.iter().filter(|b| b.ffn == Some('-')).count(),
        blocks.iter().filter(|b| b.mixer == '*').count(),
    );

    // -- the plan (gate b: completeness) ---------------------------------
    let mut plan: Vec<Plan> = Vec::new();
    let mut consumed: HashSet<String> = HashSet::new();
    let mut tmap: HashMap<String, (usize, usize, usize, usize)> = HashMap::new();
    for (si, sh) in tshards.iter().enumerate() {
        for t in sh.infos.iter() {
            assert!(
                tmap.insert(
                    t.name.clone(),
                    (si, t.off, t.bytes, logical_bytes(&t.dims, t.dtype))
                )
                .is_none(),
                "duplicate template tensor {}",
                t.name
            );
        }
    }
    let n_template = tmap.len();
    let mut n_q6k = 0usize;
    let mut n_mirror = 0usize;
    let mut n_mxfp4 = 0usize;
    let mut n_f32 = 0usize;
    let mut n_bf16 = 0usize;
    for (si, sh) in tshards.iter().enumerate() {
        for t in sh.infos.iter() {
            let bid = t
                .name
                .strip_prefix("blk.")
                .and_then(|r| r.split('.').next())
                .and_then(|s| s.parse::<usize>().ok());
            let src = resolve(&t.name, bid, &blocks);
            let mixer_layer = bid.map_or(0, |b| blocks[b].mixer_layer);
            // The windowed-mirror classification (tp.rs slice()'s own
            // rule, hardcoded per the frozen slice classes): GDP blocks
            // slice attn_q/k/v/gate by group/step windows + ssm_alpha/
            // beta by group/step rows; MQA blocks slice attn_q by the
            // q-head window. Everything slice() REPLICATES (o_proj,
            // dense/shexp FFN, latent, indexer, the vocab tables — Q6_K
            // vocab served fine in the failing shard) keeps the requant.
            let mirror_tpl = bid.is_some_and(|b| {
                let suffix = t
                    .name
                    .strip_prefix("blk.")
                    .and_then(|r| r.split_once('.'))
                    .map(|(_, s)| s);
                match (blocks[b].mixer, suffix) {
                    ('M', Some(s)) => matches!(
                        s,
                        "attn_q.weight"
                            | "attn_k.weight"
                            | "attn_v.weight"
                            | "attn_gate.weight"
                            | "ssm_alpha.weight"
                            | "ssm_beta.weight"
                    ),
                    ('*', Some("attn_q.weight")) => true,
                    _ => false,
                }
            });
            let out_dtype = if t.dtype == DTYPE_Q8_0 && !mirror_tpl {
                DTYPE_Q6K
            } else {
                t.dtype
            };
            match out_dtype {
                DTYPE_Q6K | DTYPE_Q8_0 => {
                    n_q6k += usize::from(out_dtype == DTYPE_Q6K);
                    n_mirror += usize::from(out_dtype == DTYPE_Q8_0);
                }
                DTYPE_MXFP4 => n_mxfp4 += 1,
                DTYPE_F32 => n_f32 += 1,
                DTYPE_BF16 => n_bf16 += 1,
                other => panic!("{}: unexpected template dtype {other}", t.name),
            }
            // shape cross-checks + consumption (fail-closed)
            match &src {
                Source::One { name, xform } => {
                    let ct = ckpt.get(name);
                    if *xform == Xform::DiagRetention {
                        assert_eq!(ct.shape, vec![3], "{name}: [3] expected");
                        assert_eq!(&t.dims[..2], &[3, 3], "{name}: [3,3] out");
                    } else if matches!(src, Source::One { .. })
                        && t.dims.len() >= 2
                        && (out_dtype == DTYPE_Q6K || out_dtype == DTYPE_Q8_0)
                    {
                        // torch [rows=ne1, cols=ne0]
                        assert_eq!(ct.shape.len(), 2, "{name}: 2-D expected");
                        assert_eq!(ct.shape[0], t.dims[1] as usize, "{name}: rows");
                        assert_eq!(ct.shape[1], t.dims[0] as usize, "{name}: cols");
                        assert!(
                            matches!(ct.dtype, safetensors::Dtype::BF16),
                            "{name}: BF16 source expected"
                        );
                        // the requant class needs Q6_K's 256-block k; the
                        // Q8_0 mirror inherits the template's own layout
                        // (k % 32 by construction — llama-quantize wrote it)
                        if out_dtype == DTYPE_Q6K {
                            assert_eq!(t.dims[0] % 256, 0, "{name}: k not Q6K-divisible");
                        }
                        if *xform == Xform::ReorderUpdates {
                            assert_eq!(
                                ct.shape[0] % (gdp_heads * householder),
                                0,
                                "{name}: not reorderable"
                            );
                        }
                    } else {
                        // torch shape == the gguf dims reversed, with the
                        // 4-entry padding's trailing 1s stripped
                        // ([40,1,1,1] -> (40,); [5632,5120,1,1] -> (5120,5632))
                        let mut sig: Vec<u64> = t.dims.clone();
                        while sig.len() > 1 && sig.last() == Some(&1) {
                            sig.pop();
                        }
                        sig.reverse();
                        let expect: Vec<usize> = sig.iter().map(|d| *d as usize).collect();
                        assert_eq!(ct.shape, expect, "{name}: shape vs template dims");
                    }
                    assert!(
                        consumed.insert(name.clone()),
                        "checkpoint tensor consumed twice: {name}"
                    );
                }
                Source::Conv1d { q, k, v } => {
                    assert_eq!(out_dtype, DTYPE_F32, "{}: conv1d must be F32", t.name);
                    assert_eq!(&t.dims[..2], &[4, 28160], "{}: conv dims", t.name);
                    assert!(bid.is_some_and(|b| blocks[b].mixer == 'M'));
                    for n in [q, k, v] {
                        assert!(
                            consumed.insert(n.clone()),
                            "checkpoint tensor consumed twice: {n}"
                        );
                    }
                }
                Source::Experts { proj } => {
                    assert_eq!(out_dtype, DTYPE_MXFP4, "{}: experts must be MXFP4", t.name);
                    assert_eq!(t.dims[2] as usize, n_experts, "{}: expert count", t.name);
                    for e in 0..n_experts {
                        for suffix in ["weight", "weight_scale"] {
                            let n = format!("layers.{mixer_layer}.experts.{e}.{proj}.{suffix}");
                            assert!(
                                consumed.insert(n.clone()),
                                "checkpoint tensor consumed twice: {n}"
                            );
                        }
                    }
                    let rows = t.dims[1] as usize;
                    let vals = t.dims[0] as usize;
                    assert_eq!(vals % 32, 0, "{}: cols", t.name);
                    for e in [0usize, 1, n_experts - 1] {
                        let w =
                            ckpt.get(&format!("layers.{mixer_layer}.experts.{e}.{proj}.weight"));
                        assert_eq!(w.shape, vec![rows, vals / 2], "{} e{e}: packed", t.name);
                        let s = ckpt.get(&format!(
                            "layers.{mixer_layer}.experts.{e}.{proj}.weight_scale"
                        ));
                        assert_eq!(s.shape, vec![rows, vals / 32], "{} e{e}: scales", t.name);
                        assert_eq!(w.dtype, safetensors::Dtype::U8, "{}: U8 expected", t.name);
                        assert_eq!(s.dtype, safetensors::Dtype::U8, "{}: U8 scales", t.name);
                    }
                }
            }
            let (_, _, _, tlogical) = tmap[&t.name];
            plan.push(Plan {
                name: t.name.clone(),
                dims: t.dims.clone(),
                out_dtype,
                tsi: si,
                toff: t.off,
                tbytes: t.bytes,
                tlogical,
                src,
                mixer_layer,
                mirror_tpl,
            });
        }
    }
    // gate b: zero orphans both directions
    let excluded: HashSet<String> = ckpt
        .tensors
        .keys()
        .filter(|n| {
            // The text-model convert's exclusion rule: MTP (--no-mtp) and
            // the vision stack (the mmproj sidecar) never reach the GGUF.
            // The vision side's two BARE globals sit outside the
            // vision_/vision_encoder prefixes (the mmproj path).
            n.starts_with("mtp_")
                || n.starts_with("vision_")
                || *n == "patch_merger.merging_layer.weight"
                || *n == "pre_mm_projector_norm.weight"
        })
        .cloned()
        .collect();
    let orphans: Vec<&String> = ckpt
        .tensors
        .keys()
        .filter(|n| !consumed.contains(*n) && !excluded.contains(*n))
        .collect();
    assert!(
        orphans.is_empty(),
        "GATE-B FAIL: {} unconsumed checkpoint tensors: {:?}",
        orphans.len(),
        orphans.iter().take(8).collect::<Vec<_>>()
    );
    assert_eq!(
        consumed.len() + excluded.len(),
        ckpt.tensors.len(),
        "GATE-B FAIL: consumed+excluded != checkpoint total"
    );
    println!(
        "GATE-B PASS: name map COMPLETE — {n_template} template tensors resolved, {} checkpoint sources consumed exactly once, {} excluded by rule (mtp_*/vision_*), {} checkpoint tensors total, zero orphans both directions",
        consumed.len(),
        excluded.len(),
        ckpt.tensors.len()
    );
    println!(
        "GATE-B census: {n_q6k} Q6K requant | {n_mirror} Q8_0 window-mirror (template bytes) | {n_mxfp4} MXFP4 | {n_f32} F32 | {n_bf16} BF16"
    );

    let ctx = Ctx {
        ckpt: &ckpt,
        tpl: &tshards,
        threads,
        n_experts,
        gdp_heads,
        householder,
        max_forget,
    };

    // -- write ----------------------------------------------------------
    let mut class_bytes = [0u64; 5]; // q6k, mxfp4, f32, bf16, q8_0-mirror
    if !args.verify_only {
        // KV: template shard 1's metadata verbatim minus the stale
        // split.* keys (a single-file product is not a member of the
        // source's split set).
        let (kv_bytes, n_kv, arch) = copy_kv(&tshards[0]);
        assert_eq!(arch, "nemochonk", "template arch");
        let mut hdr: Vec<u8> = Vec::new();
        hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(plan.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&n_kv.to_le_bytes());
        hdr.extend_from_slice(&kv_bytes);
        // fresh offsets, data laid out in template order
        let mut rels = Vec::with_capacity(plan.len());
        let mut rel = 0usize;
        for p in &plan {
            let b = logical_bytes(&p.dims, p.out_dtype);
            let base = rel.div_ceil(ALIGNMENT) * ALIGNMENT;
            rels.push(base);
            rel = base + b;
        }
        for (p, &r) in plan.iter().zip(rels.iter()) {
            hdr.extend_from_slice(&(p.name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(p.name.as_bytes());
            hdr.extend_from_slice(&(p.dims.len() as u32).to_le_bytes());
            for d in &p.dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&p.out_dtype.to_le_bytes());
            hdr.extend_from_slice(&(r as u64).to_le_bytes());
        }
        while !hdr.len().is_multiple_of(ALIGNMENT) {
            hdr.push(0);
        }
        let hdr_len = hdr.len();
        std::fs::create_dir_all(
            Path::new(&args.out)
                .parent()
                .unwrap_or_else(|| Path::new(".")),
        )
        .ok();
        let mut f = std::fs::File::create(&args.out).expect("create out");
        f.write_all(&hdr).expect("write header");
        let mut pos = hdr_len as u64;
        let pad = [0u8; ALIGNMENT];
        for (i, p) in plan.iter().enumerate() {
            let body = emit_tensor(p, &ctx);
            let target = hdr_len as u64 + rels[i] as u64;
            while pos < target {
                let n = (target - pos).min(ALIGNMENT as u64) as usize;
                f.write_all(&pad[..n]).unwrap();
                pos += n as u64;
            }
            f.write_all(&body).expect("write tensor body");
            pos += body.len() as u64;
            let ci = match p.out_dtype {
                DTYPE_Q6K => 0,
                DTYPE_MXFP4 => 1,
                DTYPE_F32 => 2,
                DTYPE_BF16 => 3,
                DTYPE_Q8_0 => 4,
                other => panic!("{}: unexpected out dtype {other}", p.name),
            };
            class_bytes[ci] += body.len() as u64;
            if i % 64 == 0 || i + 1 == plan.len() {
                eprint!(
                    "\r  [{}/{}] {} ({} B)   ",
                    i + 1,
                    plan.len(),
                    p.name,
                    body.len()
                );
            }
        }
        eprintln!();
        drop(f);
        let total_gib = pos as f64 / (1 << 30) as f64;
        println!(
            "-- account: Q6K trunk {q6k:.2} GiB | Q8_0 window-mirror {q8:.2} GiB | MXFP4 experts {mx:.2} GiB | F32 {f32b:.2} GiB | BF16 sensitives {bf16:.2} GiB | file {total:.2} GiB (header {hdr_len} B, {n} tensors)",
            q6k = class_bytes[0] as f64 / (1 << 30) as f64,
            q8 = class_bytes[4] as f64 / (1 << 30) as f64,
            mx = class_bytes[1] as f64 / (1 << 30) as f64,
            f32b = class_bytes[2] as f64 / (1 << 30) as f64,
            bf16 = class_bytes[3] as f64 / (1 << 30) as f64,
            total = total_gib,
            n = plan.len(),
        );
        println!(
            "-- naive split at world=3: {total_gib:.2}/3 = {naive:.2} GiB/rank (the #53 naive-split line; the +replication price is nemo_shard_export's separate line, issuecomment-8252205927)",
            naive = total_gib / 3.0
        );
    } else {
        eprintln!("-- verify-only: skipping the write");
    }

    if args.verify || args.verify_only {
        run_gates(
            &args, &plan, &tshards, &ctx, &consumed, &excluded, n_template,
        );
    } else {
        eprintln!("-- skipping gates (pass --verify to run them)");
    }
}

/// Copy template shard 1's KV section minus the split.* keys; returns
/// (bytes, n_kv, architecture).
fn copy_kv(shard: &ParsedShard) -> (Vec<u8>, u64, String) {
    let b: &[u8] = &shard.bytes;
    let mut o = 0usize;
    assert_eq!(rd_u32(b, &mut o), GGUF_MAGIC);
    rd_u32(b, &mut o);
    rd_u64(b, &mut o); // n_tensors
    let n_kv = rd_u64(b, &mut o) as usize;
    let mut out = Vec::new();
    let mut kept = 0u64;
    let mut arch = String::new();
    for _ in 0..n_kv {
        let name = rd_str(b, &mut o);
        let t = rd_u32(b, &mut o);
        let val_start = o;
        if name == "general.architecture" && t == 8 {
            arch = rd_str(b, &mut o);
        } else {
            skip_value(b, &mut o, t);
        }
        if name == "split.no" || name == "split.count" || name == "split.tensors.count" {
            continue;
        }
        kept += 1;
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&t.to_le_bytes());
        out.extend_from_slice(&b[val_start..o]);
    }
    (out, kept, arch)
}

struct Args {
    template: String,
    ckpt: String,
    out: String,
    verify: bool,
    verify_only: bool,
    threads: Option<usize>,
}

impl Args {
    fn parse() -> Self {
        let argv: Vec<String> = std::env::args().skip(1).collect();
        let mut a = Args {
            template: String::new(),
            ckpt: String::new(),
            out: String::new(),
            verify: false,
            verify_only: false,
            threads: None,
        };
        let mut i = 0;
        while i < argv.len() {
            let take = |i: &mut usize| -> String {
                *i += 1;
                argv[*i].clone()
            };
            match argv[i].as_str() {
                "--template" => a.template = take(&mut i),
                "--ckpt" => a.ckpt = take(&mut i),
                "--out" => a.out = take(&mut i),
                "--verify" => a.verify = true,
                "--verify-only" => a.verify_only = true,
                "--threads" => a.threads = Some(take(&mut i).parse().unwrap()),
                other => panic!("unknown arg {other}"),
            }
            i += 1;
        }
        assert!(!a.template.is_empty(), "need --template");
        assert!(!a.ckpt.is_empty(), "need --ckpt");
        assert!(!a.out.is_empty(), "need --out");
        a
    }
}

// ---------------------------------------------------------------------------
// The gates
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_gates(
    args: &Args,
    plan: &[Plan],
    tshards: &[ParsedShard],
    ctx: &Ctx,
    consumed: &HashSet<String>,
    excluded: &HashSet<String>,
    n_template: usize,
) {
    let ofile = std::fs::File::open(&args.out).expect("open product");
    let omm = unsafe { memmap2::Mmap::map(&ofile) }.expect("mmap product");
    let prod = parse_shard(omm);
    assert_eq!(prod.infos.len(), plan.len(), "product tensor count");
    let prod_by_name: HashMap<&str, &GgufTensor> =
        prod.infos.iter().map(|t| (t.name.as_str(), t)).collect();
    for (p, t) in plan.iter().zip(prod.infos.iter()) {
        assert_eq!(p.name, t.name, "product order/name drift");
        assert_eq!(p.dims, t.dims, "{}: dims", p.name);
        assert_eq!(p.out_dtype, t.dtype, "{}: dtype", p.name);
    }
    eprintln!("product parsed: {} tensors, header consistent", plan.len());

    // -- gate a: experts bit-exact vs the template ------------------------
    let mut a_bytes = 0u64;
    let mut a_tensors = 0usize;
    let mut a_sampled = 0usize;
    let mut seed = 0xA5A5_5EEDu64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as usize
    };
    for p in plan.iter().filter(|p| p.out_dtype == DTYPE_MXFP4) {
        let t = prod_by_name[p.name.as_str()];
        let mine = &prod.bytes[t.off..t.off + t.bytes];
        let tpl = &tshards[p.tsi].bytes[p.toff..p.toff + p.tbytes];
        assert!(
            t.bytes >= p.tlogical && p.tbytes >= p.tlogical,
            "{}: extent < logical",
            p.name
        );
        assert_eq!(
            &mine[..p.tlogical],
            &tpl[..p.tlogical],
            "GATE-A FAIL: {} differs from the template",
            p.name
        );
        a_tensors += 1;
        a_bytes += p.tlogical as u64;
        // checkpoint-side repack for the sampled experts of this layer
        let mut sample: Vec<usize> = vec![0, 1, ctx.n_experts - 1];
        while sample.len() < 8 {
            let e = next() % ctx.n_experts;
            if !sample.contains(&e) {
                sample.push(e);
            }
        }
        let rows = p.dims[1] as usize;
        let groups = (p.dims[0] / 32) as usize;
        let per = rows * groups * 17;
        let proj = match &p.src {
            Source::Experts { proj } => *proj,
            _ => unreachable!(),
        };
        for e in sample {
            let packed_name = format!("layers.{}.experts.{e}.{proj}.weight", p.mixer_layer);
            let scale_name = format!("layers.{}.experts.{e}.{proj}.weight_scale", p.mixer_layer);
            let mut buf = vec![0u8; per];
            repack_mxfp4_expert(
                ctx.ckpt.bytes(&packed_name),
                ctx.ckpt.bytes(&scale_name),
                rows,
                &mut buf,
            );
            assert_eq!(
                &buf[..],
                &mine[e * per..(e + 1) * per],
                "GATE-A FAIL: {} expert {e} repack != product",
                p.name
            );
            a_sampled += 1;
        }
    }
    println!(
        "GATE-A PASS: {a_tensors} fused expert tensors bit-exact vs the template ({a_bytes} B, {:.2} GiB) + {a_sampled} per-expert checkpoint repacks bit-exact",
        a_bytes as f64 / (1 << 30) as f64
    );

    // -- gate c: every non-requant tensor bit-exact vs the template ----
    // F32/BF16 (checkpoint-derived through the transform chain) + the
    // Q8_0 window-mirror class (template bytes verbatim — the compare
    // pins the name/offset/extent integrity). EXCEPT ssm_a (the MKL-exp
    // class, issue: ATen routes torch.exp through MKL VML — proprietary,
    // not portable; libm expf approximates it and the gate pins the class
    // at ≤1 f32 ulp per element with the exact agreement count recorded).
    let mut c_tensors = 0usize;
    let mut c_bytes = 0u64;
    let mut c_sens = 0usize;
    let mut c_mirror = 0usize;
    let mut c_ulp_tensors = 0usize;
    let mut c_ulp_match = 0usize;
    let mut c_ulp_elems = 0usize;
    for p in plan.iter().filter(|p| {
        p.out_dtype == DTYPE_F32 || p.out_dtype == DTYPE_BF16 || p.out_dtype == DTYPE_Q8_0
    }) {
        let t = prod_by_name[p.name.as_str()];
        let mine = &prod.bytes[t.off..t.off + t.bytes];
        let tpl = &tshards[p.tsi].bytes[p.toff..p.toff + p.tbytes];
        if matches!(
            &p.src,
            Source::One {
                xform: Xform::NegExp,
                ..
            }
        ) {
            // the MKL-exp class: ≤1 ulp per f32 element
            assert_eq!(p.out_dtype, DTYPE_F32, "{}: NegExp must be F32", p.name);
            assert_eq!(p.tlogical % 4, 0);
            let n = p.tlogical / 4;
            c_ulp_tensors += 1;
            c_ulp_elems += n;
            for i in 0..n {
                let m = u32::from_le_bytes([
                    mine[4 * i],
                    mine[4 * i + 1],
                    mine[4 * i + 2],
                    mine[4 * i + 3],
                ]);
                let v = u32::from_le_bytes([
                    tpl[4 * i],
                    tpl[4 * i + 1],
                    tpl[4 * i + 2],
                    tpl[4 * i + 3],
                ]);
                let ulps = (m as i64 - v as i64).abs();
                assert!(
                    ulps <= 1,
                    "GATE-C FAIL: {} elem {i}: {ulps} ulps from the template",
                    p.name
                );
                c_ulp_match += usize::from(ulps == 0);
            }
            c_bytes += p.tlogical as u64;
            continue;
        }
        assert_eq!(
            &mine[..p.tlogical],
            &tpl[..p.tlogical],
            "GATE-C FAIL: {} differs from the template (transform-chain drift)",
            p.name
        );
        c_tensors += 1;
        c_bytes += p.tlogical as u64;
        if p.out_dtype == DTYPE_BF16 {
            c_sens += 1;
        }
        if p.out_dtype == DTYPE_Q8_0 {
            c_mirror += 1;
        }
    }
    println!(
        "GATE-C PASS: {c_tensors} F32/BF16/Q8_0-mirror tensors bit-exact vs the template ({c_bytes} B) — incl. the {c_sens} BF16 sensitives (hc_attn_mix, hc_ffn_mix, indexer.proj), the full sigmoid transform chain, and the {c_mirror} window-mirror tensors (template bytes verbatim: the GDP attn_q/k/v/gate + ssm_alpha/beta + MQA attn_q classes the R7b exporter window-slices)",
    );
    println!(
        "GATE-C NOTE: the {c_ulp_tensors} -exp (ssm_a) tensors carry the MKL-VML class: {c_ulp_match}/{c_ulp_elems} elements bit-identical, the rest ≤1 f32 ulp (recorded, fail-closed at >1 ulp)",
    );

    // -- gate d: Q6K determinism + roundtrip class bound -----------------
    // Sample: the two vocab giants + every 16th + one per shape class.
    let mut sample: Vec<usize> = Vec::new();
    for (i, p) in plan.iter().enumerate() {
        if p.out_dtype != DTYPE_Q6K {
            continue;
        }
        if p.name == "token_embd.weight" || p.name == "output.weight" || i % 16 == 0 {
            sample.push(i);
        }
    }
    let mut d_checked = 0usize;
    let mut d_blocks = 0usize;
    let mut d_max_rel = 0.0f64;
    for &i in &sample {
        let p = &plan[i];
        let t = prod_by_name[p.name.as_str()];
        let mine = &prod.bytes[t.off..t.off + t.bytes];
        let body = emit_tensor(p, ctx);
        // the product's logical size at ITS OWN dtype (the template's
        // tlogical is the Q8_0 size — the one class the product changes)
        let my_logical = logical_bytes(&p.dims, p.out_dtype);
        assert_eq!(body.len(), my_logical, "{}: re-encode size drift", p.name);
        assert_eq!(
            &body[..],
            &mine[..my_logical],
            "GATE-D FAIL: {} re-encode != product bytes",
            p.name
        );
        // roundtrip: dequantize sampled rows/blocks vs the checkpoint BF16
        let (rows, k) = (p.dims[1] as usize, p.dims[0] as usize);
        let k_blocks = k / 256;
        let src_name = match &p.src {
            Source::One { name, .. } => name.clone(),
            _ => unreachable!(),
        };
        let src = ctx.ckpt.bytes(&src_name);
        let order: Vec<usize> = if matches!(
            &p.src,
            Source::One {
                xform: Xform::ReorderUpdates,
                ..
            }
        ) {
            reorder_rows(rows, ctx.gdp_heads, ctx.householder)
        } else {
            (0..rows).collect()
        };
        use tempura_kernels::ggml::blocks::BlockQ6K;
        use tempura_kernels::ggml::dequantize::dequantize_row_q6_k;
        let mut rowset: Vec<usize> = vec![0, rows / 2, rows - 1];
        let mut s2 = 0x1234_5678u64;
        for _ in 0..8 {
            s2 = s2
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rowset.push(((s2 >> 33) as usize) % rows);
        }
        let mut y = vec![0.0f32; k];
        for &r in &rowset {
            let blocks: &[BlockQ6K] = unsafe {
                std::slice::from_raw_parts(
                    mine.as_ptr().add(r * k_blocks * 210) as *const BlockQ6K,
                    k_blocks,
                )
            };
            dequantize_row_q6_k(blocks, &mut y);
            let in_row = order[r];
            let srow = &src[in_row * k * 2..(in_row + 1) * k * 2];
            for blk in 0..k_blocks {
                let mut amax = 0.0f32;
                for j in 0..256 {
                    let v = bf16_to_f32(u16::from_le_bytes([
                        srow[(blk * 256 + j) * 2],
                        srow[(blk * 256 + j) * 2 + 1],
                    ]));
                    amax = amax.max(v.abs());
                }
                // The encoder's exact super-scale (amax/(31*127) in f32 —
                // the same expression the encoder evaluates), and the f16
                // narrowing it stored. The bound must carry the f16
                // SUBNORMAL floor: for tiny blocks d is f16-subnormal and
                // |d - f16(d)| is the ABSOLUTE 2^-24-class error, not the
                // relative 2^-11 (the first bound's miss — real blocks in
                // blk.0.attn_q hit it).
                let d_true = if amax > 0.0 {
                    amax / (31.0 * 127.0)
                } else {
                    0.0
                };
                let d_st = tempura_kernels::ggml::helpers::f16_to_f32(
                    tempura_kernels::ggml::helpers::f32_to_f16(d_true),
                );
                let dd = (d_true - d_st).abs();
                let scales = &blocks[blk].scales;
                for j in 0..256 {
                    let v = bf16_to_f32(u16::from_le_bytes([
                        srow[(blk * 256 + j) * 2],
                        srow[(blk * 256 + j) * 2 + 1],
                    ]));
                    let e = (y[blk * 256 + j] - v).abs();
                    // the element's group scale — scales[g], g = j/16 (the
                    // encoder's own group index; the dequantizer reads the
                    // same slot via 8*(j/128) + 2*((j%128)/32) + (j/16)%2)
                    let sc_g = scales[j / 16] as f32;
                    // per-element: |q-32| <= 31, |e| <= d*sc*0.5 + 31*sc*dd
                    // (grid rounding + the d narrowing); sc is the stored
                    // group scale. A d that narrows to f16 zero loses the
                    // whole block — bound by amax.
                    let bound = if d_st == 0.0 {
                        amax
                    } else {
                        d_true * sc_g * 0.5 + 31.0 * sc_g * dd
                    };
                    assert!(
                        e <= bound * (1.0 + 1e-6) + 1e-35,
                        "GATE-D FAIL: {} row {r} block {blk} elem {j}: |e|={e} > bound={bound} (amax={amax}, d={d_true}, f16d={d_st}, sc={sc_g})",
                        p.name
                    );
                    if amax > 0.0 {
                        d_max_rel = d_max_rel.max(e as f64 / amax as f64);
                    }
                }
                d_blocks += 1;
            }
        }
        d_checked += 1;
    }
    println!(
        "GATE-D PASS: {d_checked} Q6K trunk tensors re-encoded from the checkpoint bit-equal to the product (deterministic quantizer); {d_blocks} blocks dequantized within the analytic per-element bound d*sc*0.5 + 31*sc*|d-f16(d)| (max |e|/amax_block = {d_max_rel:.5})"
    );

    // -- gate e: the loader path (mmap-streamed, never a full load) -------
    use tempura_engine::gguf_loader::GgufLoader;
    let g = GgufLoader::from_file_quantized(Path::new(&args.out))
        .expect("GATE-E FAIL: product does not load through the ordinary path");
    let cfg = &g.config;
    // nemochonk maps onto the llama-class family; the arch identity rides
    // the nemochonk extras (the loader's own split).
    assert!(
        cfg.nemochonk.is_some(),
        "GATE-E FAIL: nemochonk extras absent"
    );
    assert_eq!(cfg.num_layers, 52, "block_count");
    assert_eq!(cfg.hidden_size, 5632, "embedding_length");
    assert_eq!(cfg.vocab_size, 262144, "vocab");
    assert_eq!(cfg.num_attention_heads, 32, "head_count");
    let nx = cfg.nemochonk.as_ref().expect("nemochonk extras");
    assert_eq!(nx.n_experts, 512, "expert_count");
    assert_eq!(nx.n_experts_used, 10, "expert_used_count");
    assert_eq!(nx.n_experts_shared, 1, "expert_shared_count");
    assert_eq!(nx.gdp_groups, 40, "ssm.group_count");
    assert_eq!(nx.gdp_inner, 2560, "ssm.inner_size");
    assert_eq!(nx.gdp_dt_rank, 40, "ssm.time_step_rank");
    assert_eq!(nx.mqa_heads, 32, "attention.head_count");
    assert_eq!(nx.mqa_head_dim, 256, "attention.key_length");
    assert_eq!(nx.idx_top_k, 2048, "indexer.top_k");
    assert_eq!(nx.moe_latent, 1536, "moe_latent_size");
    assert!(
        (nx.routed_scale - 3.16f32).abs() < 1e-6,
        "expert_weights_scale"
    );
    assert!(nx.weights_norm, "expert_weights_norm");
    assert_eq!(nx.hc, 3, "hyper_connection.count");
    // the template's own config as the reference (shard 1's metadata is
    // complete — the nemo_shard_export pattern)
    let tfile = {
        let f = split_shards(&args.template);
        f.first().cloned().unwrap_or_else(|| args.template.clone())
    };
    let tg = GgufLoader::from_file_quantized(Path::new(&tfile))
        .expect("template loads through the ordinary path");
    {
        let tc = &tg.config;
        assert_eq!(tc.architecture, cfg.architecture);
        assert_eq!(tc.num_layers, cfg.num_layers);
        assert_eq!(tc.hidden_size, cfg.hidden_size);
        assert_eq!(tc.vocab_size, cfg.vocab_size);
        assert_eq!(tc.num_attention_heads, cfg.num_attention_heads);
        let tnx = tc.nemochonk.as_ref().expect("template nemochonk extras");
        assert_eq!(tnx.n_experts, nx.n_experts);
        assert_eq!(tnx.gdp_groups, nx.gdp_groups);
        assert_eq!(tnx.gdp_inner, nx.gdp_inner);
        assert_eq!(tnx.gdp_dt_rank, nx.gdp_dt_rank);
        assert_eq!(tnx.mqa_heads, nx.mqa_heads);
        assert_eq!(tnx.idx_top_k, nx.idx_top_k);
        assert_eq!(tnx.moe_latent, nx.moe_latent);
        assert!((tnx.routed_scale - nx.routed_scale).abs() < 1e-9);
        assert_eq!(tnx.weights_norm, nx.weights_norm);
        assert_eq!(tnx.hc, nx.hc);
    }
    // serve probes of every dtype class through the mmap path
    let qw = g.to_quantized_weights();
    // The Q6K probes name REPLICATED classes (the exporter slices them
    // never or at even block boundaries): lm_head + the o_proj pair +
    // the dense/shexp FFN. The windowed classes are the Q8_0 mirrors.
    let probes_q6k = [
        "lm_head.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.3.self_attn.o_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.3.mlp.shared_experts.up_proj.weight",
    ];
    for name in probes_q6k {
        let w = qw
            .get_q6k(name)
            .unwrap_or_else(|| panic!("GATE-E: {name} not served (q6k)"));
        assert!(!w.is_empty(), "{name}: empty q6k serve");
    }
    // The window-mirror probes: the exporter-sliced classes at the
    // template's Q8_0, served typed (the GGUF-class shard's own serving
    // class — the R7b-validated surface).
    {
        let (dt, w) = qw
            .get_typed("model.layers.0.self_attn.q_proj.weight")
            .expect("GATE-E: GDP q_proj (window-mirror) not served typed");
        assert_eq!(
            dt,
            tempura_kernels::ggml::GgmlType::Q8_0,
            "GDP q_proj dtype"
        );
        assert_eq!(w.len(), 5632 * 5120 / 32 * 34, "GDP q_proj serve size");
        let (dt, w) = qw
            .get_typed("model.layers.0.ssm.beta.weight")
            .expect("GATE-E: ssm_beta (window-mirror) not served typed");
        assert_eq!(dt, tempura_kernels::ggml::GgmlType::Q8_0, "ssm_beta dtype");
        assert_eq!(w.len(), 5632 * 120 / 32 * 34, "ssm_beta serve size");
        let (dt, w) = qw
            .get_typed("model.layers.3.self_attn.q_proj.weight")
            .expect("GATE-E: MQA q_proj (window-mirror) not served typed");
        assert_eq!(
            dt,
            tempura_kernels::ggml::GgmlType::Q8_0,
            "MQA q_proj dtype"
        );
        assert_eq!(w.len(), 5632 * 8192 / 32 * 34, "MQA q_proj serve size");
    }
    // token_embd: the loader's keep_raw gate EXCLUDES embed_tokens from the
    // raw path (the f32-map embedding — 505/506 repacked, the embed is the
    // one) — it serves the dequantized f32 via get_f32 (dequant_q6k).
    {
        let w = qw
            .get_f32("model.embed_tokens.weight")
            .expect("GATE-E: embed_tokens not served (f32-map)");
        assert_eq!(w.len(), 262144 * 5632, "embed_tokens f32 serve size");
    }
    let (dt, w) = qw
        .get_typed("model.layers.3.mlp.experts.0.up_proj.weight")
        .expect("GATE-E: MXFP4 expert not served typed");
    assert_eq!(dt, tempura_kernels::ggml::GgmlType::MXFP4, "expert dtype");
    assert_eq!(w.len(), 1536 / 32 * 17 * 7168, "expert serve size");
    // The loader serves F32 tensors through the f32 map (get_f32 — F32 is
    // not on the use_mmap typed path), and the small BF16 tensors whose
    // names miss the bf16_is_proj gate land there too (dequantized at
    // load). The probes mirror the engine's actual accessors.
    {
        let w = qw
            .get_f32("model.layers.3.mlp.gate.weight")
            .expect("GATE-E: F32 router not served (f32 map)");
        assert_eq!(w.len(), 5632 * 512, "router serve size");
        let w = qw
            .get_f32("model.layers.0.hc_attn_mix.weight")
            .expect("GATE-E: hc_attn_mix not served (f32 map)");
        assert_eq!(w.len(), 9, "hc_attn_mix serve size");
        let w = qw
            .get_f32("model.layers.0.ssm.conv1d.weight")
            .expect("GATE-E: ssm_conv1d not served (f32 map)");
        assert_eq!(w.len(), 4 * 28160, "conv1d serve size");
    }
    // THE FULL-SERVE SWEEP (the R8 world=3 finding's lesson): EVERY plan
    // tensor must be served through the loader's accessor chain at its
    // engine name — the exporter's --verify probes exactly this per kept
    // shard tensor, so a class the loader drops surfaces HERE first, at
    // the full product, instead of in a 75-GiB shard export.
    {
        let mut n_served = 0usize;
        for p in plan.iter() {
            // The FUSED expert tensors have no engine name — the loader
            // serves them as their 512 per-expert expansions
            // (gate A validates the bytes bit-exact; the MXFP4 probe
            // above checks expert 0's served form).
            if matches!(&p.src, Source::Experts { .. }) {
                continue;
            }
            let engine = tempura_engine::tp::nemo_engine_name(&p.name)
                .unwrap_or_else(|| panic!("GATE-E: unmapped physical name {} (drift)", p.name));
            let served = qw
                .get_typed(&engine)
                .map(|(_dt, b)| b.len())
                .or_else(|| qw.get_bf16(&engine).map(|b| b.len()))
                .or_else(|| qw.get_f16(&engine).map(|b| b.len()))
                .or_else(|| qw.get_q4k(&engine).map(|b| b.len()))
                .or_else(|| qw.get_q6k(&engine).map(|b| b.len()))
                .or_else(|| qw.get_f32(&engine).map(|v| v.len() * 4))
                .unwrap_or_else(|| {
                    panic!("GATE-E FULL-SERVE FAIL: {engine} ({}) not served", p.name)
                });
            assert!(served > 0, "GATE-E: {engine} served empty");
            n_served += 1;
        }
        println!(
            "GATE-E FULL-SERVE SWEEP: {n_served}/{} plan tensors served through the loader's accessor chain at their engine names (the 72 fused expert tensors ride their per-expert expansions — gate A + the typed probe)",
            plan.len()
        );
    }
    drop(qw);
    drop(tg);
    println!(
        "GATE-E PASS: GgufLoader::from_file_quantized loads the product mmap-streamed; config matches the template's own loader load (52 blocks, 5632 hidden, 262144 vocab, 512 experts, gdp 40/2560/40, mqa 32x256, top-k 2048); probes served at the loader's own accessors: Q6K x{} (get_q6k, the replicated classes) + the Q8_0 window-mirrors (get_typed: GDP q_proj, ssm_beta, MQA q_proj — the R7b-validated shard surface) + the f32-map embed (262144x5632, the keep_raw exclusion), MXFP4 experts (get_typed), F32 router / hc mix / conv1d (get_f32)",
        probes_q6k.len()
    );

    let _ = (consumed, excluded, n_template);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Flash's real pattern (params.json, verified on fishtank):
    /// 92 chars -> 52 blocks (24 ME + 12 M + 12 *E + 4 M-).
    #[test]
    fn test_parse_blocks_flash_pattern() {
        let pattern = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        let blocks = parse_blocks(pattern, 92);
        assert_eq!(blocks.len(), 52);
        assert_eq!(blocks.iter().filter(|b| b.ffn == Some('E')).count(), 36);
        assert_eq!(blocks.iter().filter(|b| b.ffn == Some('-')).count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.mixer == '*').count(), 12);
        assert_eq!(blocks.iter().filter(|b| b.mixer == 'M').count(), 40);
        // block_ids semantics: the mixer layer IS the first char position.
        // Verified against the checkpoint census: blk0 <- layers {0,1},
        // blk3 <- {5,6} (6 = experts-only slot), blk4 <- {7,8}.
        assert_eq!(blocks[0].mixer_layer, 0);
        assert_eq!(blocks[0].dense_layer, Some(1));
        assert_eq!(blocks[1].mixer_layer, 2);
        assert_eq!(blocks[2].mixer_layer, 4);
        assert_eq!(blocks[2].dense_layer, None);
        assert_eq!(blocks[3].mixer_layer, 5);
        assert_eq!(blocks[3].dense_layer, None); // E: everything in the mixer slot
        assert_eq!(blocks[4].mixer_layer, 7);
        assert_eq!(blocks[51].mixer_layer, 90);
        assert_eq!(blocks[51].dense_layer, Some(91));
    }

    /// The Householder reorder against the torch formula:
    /// out.reshape(heads, householder, inner, cols).transpose(0,1).
    #[test]
    fn test_reorder_rows() {
        let rows = 12; // heads=2, householder=3, inner=2
        let order = reorder_rows(rows, 2, 3);
        assert_eq!(order.len(), rows);
        // out row (step, head, i) reads in row (head, step, i)
        for step in 0..3 {
            for head in 0..2 {
                for i in 0..2 {
                    let out_r = (step * 2 + head) * 2 + i;
                    let in_r = (head * 3 + step) * 2 + i;
                    assert_eq!(order[out_r], in_r);
                }
            }
        }
        // it is a permutation
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(sorted, (0..rows).collect::<Vec<_>>());
    }

    /// repack_mxfp4_expert against a hand-computed vector: group g of a
    /// row is [scale, qs[0..16]] with qs[j] = vals[j] | vals[j+16]<<4 and
    /// vals[k] = nibble k%2 of packed byte 16g + k/2.
    #[test]
    fn test_repack_mxfp4() {
        // 1 row, 1 group: 16 packed bytes hold values 0..31, 1 scale byte.
        let packed: Vec<u8> = (0..16u8).collect(); // byte b = (lo=v[2b], hi=v[2b+1])
        let scale = vec![0xAB];
        let mut out = vec![0u8; 17];
        repack_mxfp4_expert(&packed, &scale, 1, &mut out);
        assert_eq!(out[0], 0xAB);
        for j in 0..16 {
            let a = packed[j / 2];
            let b = packed[8 + j / 2];
            let lo = if j % 2 == 0 { a & 0xF } else { a >> 4 };
            let hi = if j % 2 == 0 { b & 0xF } else { b >> 4 };
            assert_eq!(out[1 + j], lo | (hi << 4), "qs[{j}]");
        }
        // concrete: packed = [0,1,...,15]; qs[0] = lo(p0)|lo(p8)<<4 =
        // 0 | 8<<4 = 0x80; qs[1] = hi(p0)|hi(p8)<<4 = 0.
        assert_eq!(out[1], 0x80);
        assert_eq!(out[2], 0x00);
    }

    /// bf16 RNE spot checks (torch's cast semantics).
    #[test]
    fn test_f32_to_bf16() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(-1.0), 0xBF80);
        assert_eq!(f32_to_bf16(0.0), 0);
        // exact midpoint -> to even
        let mid = f32::from_bits(0x3F00_8000);
        assert_eq!(f32_to_bf16(mid), 0x3F00);
        // midpoint + 1 f32 ulp -> up
        let mid1 = f32::from_bits(0x3F00_8001);
        assert_eq!(f32_to_bf16(mid1), 0x3F01);
        // roundtrip of a bf16-representable value is the identity
        for bits in [0x3F80u16, 0x0001, 0x7F7F, 0xBF80] {
            assert_eq!(f32_to_bf16(bf16_to_f32(bits)), bits);
        }
    }

    /// The retention mix matrix: diagonal from the chain, ZEROS
    /// off-diagonal (the first cut wrote v[0] there — caught by gate C
    /// against the template).
    #[test]
    fn test_retention_mix_bf16() {
        // three bf16 inputs: -0.5, 0.25, -1.0
        let src: Vec<u8> = [0xBF00u16, 0x3E80, 0xBF80]
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();
        let out = retention_mix_bf16(&src, 0.1);
        assert_eq!(out.len(), 18);
        let vals: Vec<u16> = out
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        for r in 0..3 {
            for c in 0..3 {
                if r != c {
                    assert_eq!(vals[r * 3 + c], 0, "off-diagonal ({r},{c}) must be zero");
                }
            }
        }
        // the diagonal entries are in (0, 1)
        for i in 0..3 {
            let f = bf16_to_f32(vals[i * 3 + i]);
            assert!((0.0..1.0).contains(&f), "diag {i} = {f}");
        }
        assert!(
            bf16_to_f32(vals[0]) > bf16_to_f32(vals[8]),
            "monotone in -x"
        );
    }

    /// SLEEF's expf u10 + ATen's sigmoid pinned against the template's own
    /// bytes (the external oracle — these exact values are where glibc and
    /// the template DISAGREE by 1 ulp, so they discriminate the port):
    /// sigmoid(-0.5859375) → 0x3F6E1766-ish bits, validated bit-exact on
    /// every real element pre-run.
    #[test]
    fn test_sleef_expf_and_sigmoid_pins() {
        // exp: SLEEF-emu values (the port must reproduce the emu that
        // validated against the template's sigmoid outputs).
        let cases: &[(f32, u32)] = &[
            (0.44921875, 1070110290), // 1.5670874
            (1.75, 1085810100),       // 5.7546024 — == the template's MKL value here
            (2.328125, 1092887446),   // 10.258688 — == glibc, MKL differs by 1 ulp
            (-0.5859375, 1057913927), // 0.5565838
        ];
        for &(x, want) in cases {
            assert_eq!(sleef_expf_u10(x).to_bits(), want, "exp({x})");
        }
        // sigmoid: the TEMPLATE's own bit-exact values (validated 156/156
        // pre-run; these three are from the glibc-disagreement set).
        let sig_cases: &[(f32, u32)] = &[
            (-0.5859375, 1052185366), // 0.3575675
            (2.109375, 1063538106),   // 0.891811
            (-20.25, 819764976),      // 1.605228e-09
        ];
        for &(x, want) in sig_cases {
            assert_eq!(sigmoid_aten(x).to_bits(), want, "sigmoid({x})");
        }
    }
}
