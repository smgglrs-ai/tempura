//! nemo_shard_export — the nemochonk per-rank TP+EP shard writer (R7b, #50).
//!
//! The STAGING-TIME rank split frozen on #50 issuecomment-8241982887 §4.2
//! with the rung plan's GATHER deviation (issuecomment-8249456175 §2.1).
//! This tool writes each rank's shard as its own loadable GGUF, splicing
//! at the RAW FILE level after the round-29/30 `q4_shard_export`
//! template: the metadata section copied verbatim (minus the stale
//! `split.*` keys — the shard is not a member of the source's split
//! set), the kept tensor infos rewritten with fresh offsets, the raw
//! quantized bytes copied extent-for-extent — NO dequant/requant, no
//! format drift. Every split window comes from `tp.rs`
//! (`validate_nemochonk_composed_tp_ep` + `stamp_rank_nemo` — the SINGLE
//! SOURCE OF TRUTH the loader's stamp-reading and the R7c composed
//! forward consume):
//!
//! - **EP experts**: the rank's block of the fused 3-D
//!   `blk.N.ffn_{up,down}_exps.weight` (expert-major along ne2, the
//!   official convert writes [k, n, E, 1]) expanded to per-expert
//!   pre-split names with GLOBAL ids — the loader maps them exactly as
//!   it splits the fused form. Native MXFP4 bytes, raw splice.
//! - **GDP blocks (kv=0)**: the group-window row/element slices —
//!   attn_q (group-major), attn_k/attn_v/ssm_beta (step-major,
//!   per-Householder-step ranges), attn_gate/ssm_alpha (group-major),
//!   ssm_conv1d (the [q | k(r-major) | v(r-major)] channel ranges), and
//!   the 1-D per-group ssm_a / ssm_dt.bias.
//! - **MQA blocks (kv=1)**: attn_q by q-head window (padded envelope,
//!   zero pad rows); attn_k/v + indexer.* REPLICATE.
//! - **attn_output (o_proj) REPLICATED full-width** — the GATHER
//!   deviation: bit-exactness vs mono needs the identical full-width
//!   output GEMM on every rank (criterion 1 overrides the freeze's
//!   ring-allreduce §4.4).
//! - **Vocab**: token_embd + output (untied lm_head) row-sharded, the
//!   round-27 padded envelope, pad rows ZERO.
//! - **Everything else replicated** (routers/latent/shared-expert/
//!   dense-FFN/norms/hc/indexer — the identical-input invariant).
//!
//! Stamps (the loader's rank-local config path, R7b task 3):
//! `tempura.tp.embedding_sliced` (u32 1 — the vocab_size-from-embed
//! heuristic must not clobber the global vocab), `tempura.tp.rank`,
//! `tempura.tp.world`, and `{arch}.vocab_size` when the source metadata
//! lacks it.
//!
//! `--verify` gates the export the way the round demands: the shard
//! loads through the ordinary `GgufLoader::from_file_quantized` path
//! (config extraction, stamp reading, name mapping, typed mmap
//! registration) and every loader-served tensor is bit-exact against
//! the SOURCE FILES' raw bytes at the plan's windows — replicated
//! bit-identical, windowed == the correct slice, foreign experts
//! ABSENT, pads zero. Single-file sources additionally cross-check the
//! FULL model's loader path against the same raw bytes (the Nano's
//! both-sides loader-path gate; the Flash's source is a RAM-exceeding
//! split set — its full-model loader load is impossible on 125 GB and
//! the raw-side comparison carries the gate, honestly recorded).
//!
//! The per-rank byte accounting is COMPUTED AND PRINTED against the #53
//! ladder line on every export (class-summed, replication included).
//!
//! Usage:
//!   nemo_shard_export --in model.gguf --world 2 --rank R --out shard.gguf [--verify]
use std::io::Write as _;
use std::path::Path;

/// The export's per-class byte accounting (the #53 ladder comparison).
#[derive(Clone, Copy, PartialEq)]
enum Class {
    Ep,
    Gdp,
    Mqa,
    Vocab,
    Repl,
}

impl Class {
    fn label(self) -> &'static str {
        match self {
            Class::Ep => "EP experts",
            Class::Gdp => "GDP group-slices",
            Class::Mqa => "MQA q-windows",
            Class::Vocab => "vocab windows",
            Class::Repl => "replicated",
        }
    }
}

struct Args {
    input: String,
    world: u32,
    rank: u32,
    out: String,
    verify: bool,
    dump: bool,
    dump_filter: Option<String>,
    /// The #53 ladder line in GiB (auto-detected for the two known
    /// classes; the explicit override wins).
    ladder_gib: Option<f64>,
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        input: String::new(),
        world: 2,
        rank: 0,
        out: String::new(),
        verify: false,
        dump: false,
        dump_filter: None,
        ladder_gib: None,
    };
    let mut i = 0;
    while i < argv.len() {
        let take = |i: &mut usize| -> String {
            *i += 1;
            argv[*i].clone()
        };
        match argv[i].as_str() {
            "--in" => a.input = take(&mut i),
            "--world" => a.world = take(&mut i).parse().unwrap(),
            "--rank" => a.rank = take(&mut i).parse().unwrap(),
            "--out" => a.out = take(&mut i),
            "--verify" => a.verify = true,
            "--dump" => a.dump = true,
            "--dump-filter" => a.dump_filter = Some(take(&mut i)),
            "--ladder-gib" => a.ladder_gib = Some(take(&mut i).parse().unwrap()),
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    assert!(!a.input.is_empty(), "need --in");
    if !a.dump {
        assert!(!a.out.is_empty(), "need --out (or --dump)");
    }
    a
}

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE
const ALIGNMENT: usize = 32;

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
        0 | 1 | 7 => *o += 1,    // u8, i8, bool
        2 | 3 => *o += 2,        // u16, i16
        4 | 5 | 6 => *o += 4,    // u32, i32, f32
        10 | 11 | 12 => *o += 8, // u64, i64, f64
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

/// One parsed tensor-info.
struct ShardInfo {
    name: String,
    dims: Vec<u64>,
    dtype: u32,
    bytes: usize,
    /// (shard index, absolute byte offset within that shard's file)
    src: (usize, usize),
}

/// One parsed GGUF shard (header + tensor-infos; data accessed by slice).
struct ParsedShard {
    bytes: memmap2::Mmap,
    infos: Vec<ShardInfo>,
}

fn parse_shard(bytes: memmap2::Mmap) -> ParsedShard {
    let b: &[u8] = &bytes;
    let mut o = 0usize;
    assert_eq!(rd_u32(b, &mut o), GGUF_MAGIC, "not a gguf");
    let ver = rd_u32(b, &mut o);
    assert_eq!(ver, 3, "gguf v3 only");
    let n_tensors = rd_u64(b, &mut o) as usize;
    let n_kv = rd_u64(b, &mut o) as usize;
    let _ = n_kv;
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
        let offset = rd_u64(b, &mut o) as usize;
        offsets.push(offset);
        infos.push(ShardInfo {
            name,
            dims,
            dtype,
            bytes: 0,
            src: (0, 0),
        });
    }
    let data_start = o.div_ceil(ALIGNMENT) * ALIGNMENT;
    // extents by offset adjacency (the loader's own robustness trick)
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
        infos[idx].src = (0, data_start + offsets[idx]);
    }
    ParsedShard { bytes, infos }
}

/// Detect `-NNNNN-of-MMMMM.gguf` and return the shard paths (empty = not
/// split).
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

/// The fused expert id of a PHYSICAL tensor name (`_exps.{e}` pre-split
/// form or the `mlp.experts.{e}` weights-map form); None for non-expert
/// names.
fn expert_id_of(name: &str) -> Option<usize> {
    if let Some(i) = name.find("_exps.") {
        let e = name[i + "_exps.".len()..].strip_suffix(".weight")?;
        return e.parse().ok();
    }
    if let Some(i) = name.find(".mlp.experts.") {
        let e = name[i + ".mlp.experts.".len()..].split('.').next()?;
        return e.parse().ok();
    }
    None
}

/// A fused expert tensor (`blk.N.ffn_{gate,up,down}_exps.weight`,
/// expert-major along ne2 — the official nemochonk convert writes
/// [k, n, E, 1], normalized to 3-D like the loader's
/// split_fused_deepseek_exps)?
fn fused_experts_nemo(name: &str, dims: &[u64]) -> Option<(String, &'static str, usize)> {
    let dims: &[u64] = if dims.len() == 4 && dims[3] == 1 {
        &dims[..3]
    } else {
        dims
    };
    if dims.len() != 3 {
        return None;
    }
    let stem = name.strip_suffix(".weight")?;
    if !stem.ends_with("_exps") {
        return None; // pre-split form ("_exps.{e}")
    }
    let tail = stem.strip_prefix("blk.")?;
    let blk = tail.split('.').next()?.to_string();
    let p = if stem.ends_with("ffn_gate_exps") {
        "ffn_gate"
    } else if stem.ends_with("ffn_up_exps") {
        "ffn_up"
    } else if stem.ends_with("ffn_down_exps") {
        "ffn_down"
    } else {
        return None;
    };
    Some((blk, p, dims[2] as usize))
}

/// One emitted tensor: contiguous copy ranges (assembly order) plus a
/// zero-pad tail.
#[derive(Clone)]
struct Out {
    name: String,
    dims: Vec<u64>,
    dtype: u32,
    /// total bytes (parts sum + pad)
    bytes: usize,
    /// (shard index, absolute offset, len) per contiguous source range
    parts: Vec<(usize, usize, usize)>,
    /// zero-pad tail bytes
    pad: usize,
    class: Class,
}

/// Logical byte size of a GGUF tensor from (dims, raw dtype) — the
/// loader computes the same; the comparisons slice extents to this.
/// (The kernels' canonical id 39 = MXFP4 — the type-39 collision only
/// exists for arch "bitnet", which nemochonk is not.)
fn logical_bytes(dims: &[u64], dtype: u32) -> usize {
    let t = tempura_kernels::ggml::GgmlType::from_u32(dtype)
        .unwrap_or_else(|| panic!("unknown ggml dtype {dtype}"));
    let n: u64 = dims.iter().product();
    (n as usize / t.block_size()) * t.type_size()
}

fn main() {
    let a = parse_args();
    let files = split_shards(&a.input);
    let files: Vec<String> = if files.is_empty() {
        vec![a.input.clone()]
    } else {
        files
    };
    eprintln!("source shards: {:?}", files);

    // The GLOBAL config (shard 1's metadata is complete — the split sets
    // carry all keys in shard 1).
    let cfg = {
        let g = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(Path::new(
            files.first().unwrap(),
        ))
        .expect("parse source (config)");
        println!(
            "source: arch={:?} blocks={} h={} vocab={} experts={}",
            g.config.architecture,
            g.config.num_layers,
            g.config.hidden_size,
            g.config.vocab_size,
            g.config.n_experts
        );
        g.config
    };
    let nx = cfg
        .nemochonk
        .as_ref()
        .expect("source is not a nemochonk GGUF");
    let kinds = cfg.layer_kinds.as_ref().expect("layer kinds").clone();

    // The plan — the single source of truth (tp.rs).
    let plan = tempura_engine::tp::stamp_rank_nemo(
        tempura_engine::tp::validate_nemochonk_composed_tp_ep(&cfg, a.world)
            .unwrap_or_else(|e| panic!("validate: {e}")),
        &cfg,
        tempura_engine::tp::TpShard::new(a.rank, a.world),
    )
    .unwrap_or_else(|e| panic!("rank stamp: {e}"));
    println!(
        "rank {} of {}: experts [{}, {}) of {} | GDP groups [{}, {}) of {} \
         | MQA q-head envelope {} (real {}) of {} | vocab [{}, {}) env {} of V {} (V' {})",
        a.rank,
        a.world,
        plan.ep_lo,
        plan.ep_lo + plan.ep_len,
        plan.n_experts,
        plan.gdp_lo,
        plan.gdp_lo + plan.gdp_len,
        plan.gdp_groups,
        plan.mqa_env(),
        plan.mqa_real(),
        plan.mqa_global(),
        plan.base.vocab_lo,
        plan.base.vocab_lo + plan.base.vocab_loc,
        plan.base.vocab_loc,
        plan.vocab_global(),
        plan.base.vocab_loc * a.world as usize,
    );

    // Parse every source shard (mmap); build the kept EMIT list.
    let mut shards: Vec<ParsedShard> = Vec::with_capacity(files.len());
    let mut total_infos = 0usize;
    let mut kept: Vec<Out> = Vec::new();
    for (si, f) in files.iter().enumerate() {
        let file = std::fs::File::open(f).expect("open shard");
        let mm = unsafe { memmap2::Mmap::map(&file) }.expect("mmap shard");
        let p = parse_shard(mm);
        for t in p.infos.iter() {
            total_infos += 1;
            // EP: the rank's expert block, expanded to pre-split names
            // with GLOBAL ids (the loader maps them exactly as it splits
            // the fused form).
            if let Some((blk, proj, n_e)) = fused_experts_nemo(&t.name, &t.dims) {
                assert!(
                    t.bytes % n_e == 0,
                    "fused tensor not expert-divisible: {}",
                    t.name
                );
                let part = t.bytes / n_e;
                for e in plan.ep_lo..plan.ep_lo + plan.ep_len {
                    kept.push(Out {
                        name: format!("blk.{blk}.{proj}_exps.{e}.weight"),
                        dims: vec![t.dims[0], t.dims[1]],
                        dtype: t.dtype,
                        bytes: part,
                        parts: vec![(si, t.src.1 + e * part, part)],
                        pad: 0,
                        class: Class::Ep,
                    });
                }
                continue;
            }
            // The pre-split expert form (defensive — a re-split source):
            // keep only the rank's block.
            if let Some(e) = expert_id_of(&t.name) {
                if e >= plan.ep_lo && e < plan.ep_lo + plan.ep_len {
                    kept.push(Out {
                        name: t.name.clone(),
                        dims: t.dims.clone(),
                        dtype: t.dtype,
                        bytes: t.bytes,
                        parts: vec![(si, t.src.1, t.bytes)],
                        pad: 0,
                        class: Class::Ep,
                    });
                }
                continue;
            }
            // The window slices (tp.rs plan — physical namespace here).
            if let Some(sl) = plan.slice(&t.name, &kinds) {
                // R8 guard: the slice's byte math (uniform unit per
                // sliced row) and the loader's per-class accessors are
                // validated against the GGUF-template dtype surface
                // (F32/F16/Q8_0 for the windowed classes). A source
                // carrying a windowed-class tensor at a different dtype
                // (the official-class converter's first cut put ssm_beta
                // at Q6_K) breaks BOTH silently-because-self-consistently
                // (the RAW stage compares the plan's own ranges) — fail
                // LOUDLY at plan time, before a single byte is written,
                // naming the tensor (the R7c vacuous-PASS lesson).
                // EXCEPTION — the VOCAB class (token_embd/output): a
                // dim-0 ROW slice is block-aligned by construction when
                // the inner axis divides 256 (the Flash's 5632 = 22
                // blocks/row), so Q6_K rows are semantically exact —
                // the official-class product carries the lm_head/embed
                // at Q6K (the converter owner's choice, proven served
                // through the q6k accessor chain).
                let vocab_q6k = matches!(t.name.as_str(), "token_embd.weight" | "output.weight")
                    && t.dtype == 14;
                if vocab_q6k {
                    let inner = t.dims[0] as usize;
                    assert!(
                        inner % 256 == 0 && t.bytes % (t.dims[1] as usize) == 0,
                        "vocab Q6K row slice not block-aligned: {} dims {:?}",
                        t.name,
                        t.dims
                    );
                } else {
                    assert!(
                        matches!(t.dtype, 0 | 1 | 8),
                        "windowed-class tensor {} carries dtype {} — the slice/loader surface is validated for F32/F16/Q8_0 only (the template's set); fix the SOURCE's dtype policy for this class",
                        t.name,
                        t.dtype
                    );
                }
                let dim_idx = if sl.flat { 0 } else { 1 };
                assert!(
                    t.dims.len() > dim_idx,
                    "slice needs the dim: {} dims {:?}",
                    t.name,
                    t.dims
                );
                let src_len = t.dims[dim_idx] as usize;
                assert!(
                    t.bytes % src_len == 0,
                    "sliced dim not byte-divisible: {} ({}/{} bytes)",
                    t.name,
                    t.bytes,
                    src_len
                );
                let unit = t.bytes / src_len;
                let mut parts = Vec::with_capacity(sl.ranges.len());
                let mut copied = 0usize;
                for (lo, rows) in &sl.ranges {
                    let len = rows * unit;
                    if len > 0 {
                        parts.push((si, t.src.1 + lo * unit, len));
                    }
                    copied += len;
                }
                let pad = sl.pad_rows * unit;
                let mut dims = t.dims.clone();
                dims[dim_idx] = sl.out_len as u64;
                let blk = t
                    .name
                    .strip_prefix("blk.")
                    .and_then(|r| r.split('.').next())
                    .and_then(|s| s.parse::<usize>().ok());
                let is_gdp = blk
                    .map(|b| kinds[b] == tempura_engine::config::LayerKind::DeltaNet)
                    .unwrap_or(false);
                let class = if t.name == "token_embd.weight" || t.name == "output.weight" {
                    Class::Vocab
                } else if is_gdp {
                    Class::Gdp
                } else {
                    Class::Mqa
                };
                kept.push(Out {
                    name: t.name.clone(),
                    dims,
                    dtype: t.dtype,
                    bytes: copied + pad,
                    parts,
                    pad,
                    class,
                });
                continue;
            }
            // Everything else replicates (identical-input invariant).
            kept.push(Out {
                name: t.name.clone(),
                dims: t.dims.clone(),
                dtype: t.dtype,
                bytes: t.bytes,
                parts: vec![(si, t.src.1, t.bytes)],
                pad: 0,
                class: Class::Repl,
            });
        }
        shards.push(p);
    }
    println!(
        "{} physical tensors in source, emitting {} (fused experts expanded to the rank block [{},{}))",
        total_infos,
        kept.len(),
        plan.ep_lo,
        plan.ep_lo + plan.ep_len
    );

    if a.dump {
        let want = |name: &str| match &a.dump_filter {
            Some(f) => name.contains(f.as_str()),
            None => true,
        };
        for t in kept.iter() {
            if want(&t.name) {
                println!(
                    "{} dims={:?} dtype={} bytes={} parts={} pad={} class={}",
                    t.name,
                    t.dims,
                    t.dtype,
                    t.bytes,
                    t.parts.len(),
                    t.pad,
                    t.class.label()
                );
            }
        }
        return;
    }

    // Layout: header = [magic u32][ver u32][n_tensors u64][n_kv u64] +
    // the source KV (verbatim minus the stale split.* keys) + the stamps.
    let mut arch_str = String::new();
    let mut kv_names: Vec<String> = Vec::new();
    let mut stripped_kv: u64 = 0;
    let kv_bytes: Vec<u8> = {
        let b: &[u8] = &shards[0].bytes;
        let mut o = 0usize;
        assert_eq!(rd_u32(b, &mut o), GGUF_MAGIC);
        rd_u32(b, &mut o);
        let _n_tensors = rd_u64(b, &mut o);
        let n_kv = rd_u64(b, &mut o) as usize;
        let mut out = Vec::new();
        for _ in 0..n_kv {
            let name = rd_str(b, &mut o);
            let t = rd_u32(b, &mut o);
            let val_start = o;
            if name == "general.architecture" && t == 8 {
                arch_str = rd_str(b, &mut o);
            } else {
                skip_value(b, &mut o, t);
            }
            // The split.* keys describe the SOURCE's split set — the
            // shard is a standalone file; carrying them would lie to
            // downstream splitters.
            if name == "split.no" || name == "split.count" || name == "split.tensors.count" {
                stripped_kv += 1;
                continue;
            }
            kv_names.push(name.clone());
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&t.to_le_bytes());
            out.extend_from_slice(&b[val_start..o]);
        }
        out
    };
    assert!(
        !arch_str.is_empty(),
        "no general.architecture in source metadata"
    );
    let mut kv_bytes = kv_bytes;
    let mut extra_kv: u64 = 0;
    {
        // The stamps: [name-len u64][name][type u32 = 4][u32 value].
        let mut stamp = |key: &str, val: u32| {
            kv_bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
            kv_bytes.extend_from_slice(key.as_bytes());
            kv_bytes.extend_from_slice(&4u32.to_le_bytes());
            kv_bytes.extend_from_slice(&val.to_le_bytes());
            extra_kv += 1;
        };
        stamp("tempura.tp.embedding_sliced", 1);
        stamp("tempura.tp.rank", a.rank);
        stamp("tempura.tp.world", a.world);
        // The explicit global vocab — the loader's verbatim-vocab guard
        // pairs with embedding_sliced; qwen4-style GGUFs without the
        // {arch}.vocab_size key need it (the nemochonk converts carry
        // it; stamp only when absent).
        let vocab_key = format!("{arch_str}.vocab_size");
        if !kv_names.iter().any(|k| *k == vocab_key) {
            stamp(&vocab_key, cfg.vocab_size as u32);
        }
    }
    let n_kv: u64 = {
        let b: &[u8] = &shards[0].bytes;
        u64::from_le_bytes(b[16..24].try_into().unwrap())
    } - stripped_kv
        + extra_kv;
    let mut hdr: Vec<u8> = Vec::new();
    hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(kept.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv_bytes);
    // infos with fresh relative offsets
    let mut rel = 0usize;
    let mut rels = Vec::with_capacity(kept.len());
    for t in &kept {
        let base = rel.div_ceil(ALIGNMENT) * ALIGNMENT;
        rels.push(base);
        rel = base + t.bytes;
    }
    for (k, t) in kept.iter().enumerate() {
        hdr.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(t.name.as_bytes());
        hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&t.dtype.to_le_bytes());
        hdr.extend_from_slice(&(rels[k] as u64).to_le_bytes());
    }
    while !hdr.len().is_multiple_of(ALIGNMENT) {
        hdr.push(0);
    }
    let hdr_len = hdr.len();

    // Stream-write: each part copies its source range; the pad tail
    // writes ZERO bytes (an EMPTY range copies nothing — its offset may
    // sit past the source tensor's extent by construction).
    let mut f = std::fs::File::create(&a.out).expect("create out");
    f.write_all(&hdr).expect("write header");
    let mut pos = hdr_len as u64;
    let pad = [0u8; ALIGNMENT];
    for (k, t) in kept.iter().enumerate() {
        let want = hdr_len as u64 + rels[k] as u64;
        while pos < want {
            let n = (want - pos).min(ALIGNMENT as u64) as usize;
            f.write_all(&pad[..n]).unwrap();
            pos += n as u64;
        }
        for (si, abs, len) in &t.parts {
            let src: &[u8] = &shards[*si].bytes[*abs..*abs + *len];
            let mut off = 0usize;
            while off < src.len() {
                let n = (src.len() - off).min(64 << 20);
                f.write_all(&src[off..off + n]).expect("write tensor data");
                off += n;
            }
            pos += *len as u64;
        }
        if t.pad > 0 {
            let zeros = [0u8; 65536];
            let mut left = t.pad;
            while left > 0 {
                let n = left.min(zeros.len());
                f.write_all(&zeros[..n]).expect("write pad");
                left -= n;
            }
            pos += t.pad as u64;
        }
    }
    let file_gib = pos as f64 / (1 << 30) as f64;

    // The per-class byte accounting against the #53 ladder line.
    let mut class_bytes = [0u64; 5];
    for t in &kept {
        class_bytes[t.class as usize] += t.bytes as u64;
    }
    let data_bytes: u64 = class_bytes.iter().sum();
    let src_total: u64 = shards
        .iter()
        .map(|s| s.infos.iter().map(|t| t.bytes as u64).sum::<u64>())
        .sum();
    let even = src_total as f64 / a.world as f64 / (1 << 30) as f64;
    println!(
        "-- account rank {rank}: EP {ep:.2} GiB | GDP {gdp:.2} | MQA {mqa:.2} | \
         vocab {voc:.2} | replicated {rep:.2} | data {data:.2} | file {file:.2} \
         (header {hdr} B, {n} tensors)",
        rank = a.rank,
        ep = class_bytes[Class::Ep as usize] as f64 / (1 << 30) as f64,
        gdp = class_bytes[Class::Gdp as usize] as f64 / (1 << 30) as f64,
        mqa = class_bytes[Class::Mqa as usize] as f64 / (1 << 30) as f64,
        voc = class_bytes[Class::Vocab as usize] as f64 / (1 << 30) as f64,
        rep = class_bytes[Class::Repl as usize] as f64 / (1 << 30) as f64,
        data = data_bytes as f64 / (1 << 30) as f64,
        file = file_gib,
        hdr = hdr_len,
        n = kept.len(),
    );
    let ladder = a.ladder_gib.or_else(|| {
        // The two known #53 classes
        if cfg.num_layers == 52 && cfg.hidden_size == 5632 {
            Some(108.7)
        } else if cfg.num_layers == 40 && cfg.hidden_size == 3072 {
            Some(26.5)
        } else {
            None
        }
    });
    match ladder {
        Some(line) => {
            let delta = 100.0 * (file_gib / line - 1.0);
            println!(
                "-- ladder (#53): line {line} GiB, rank {file_gib:.2} GiB -> delta {delta:+.2}% {}",
                if delta.abs() <= 2.0 {
                    "[within ±2%]"
                } else {
                    "[OUTSIDE ±2% — record it]"
                }
            );
        }
        None => println!("-- ladder: no known #53 line for this model class"),
    }
    println!(
        "-- even split of source ({src:.2} GiB / {world}) = {even:.2} GiB, \
         per-rank over the even split {over:+.2} GiB (the replication price)",
        src = src_total as f64 / (1 << 30) as f64,
        world = a.world,
        over = data_bytes as f64 / (1 << 30) as f64 - even,
    );
    drop(shards); // close source mmaps
    drop(f);

    if a.verify {
        verify(&a.input, &a.out, &cfg, &plan, &kinds, &kept, nx.n_experts);
    }
}

/// The shard-vs-full gate, three stages:
///
/// 1. **RAW byte-equality (the split oracle)**: the shard FILE's raw
///    tensor bytes vs the SOURCE FILES' raw bytes at the plan's windows
///    (physical names both sides — replicated bit-identical, windowed ==
///    the correct slice, EP == the source's expert part, pads zero,
///    nothing dropped, nothing foreign). No dequant anywhere — the
///    quantized bytes are the ground truth.
/// 2. **LOADER PATH**: the shard loads through the ordinary
///    `GgufLoader::from_file_quantized` path; the rank-local config
///    comes out of the stamps; every kept physical name maps to an
///    engine name the loader SERVES (typed/bf16/f16/f32 maps) with a
///    compatible logical size; no foreign expert is served.
/// 3. **BOTH SIDES (single-file source — the Nano)**: the FULL model
///    loads through the same loader path; every kept tensor's
///    loader-served form matches the shard's loader-served form at the
///    window — loader-vs-loader, so the loader's own dequantizations
///    (the f32-map embedding) cancel. The Flash's split source exceeds
///    RAM for the full-model load — its stage-3 is honestly skipped and
///    stages 1+2 carry the gate.
#[allow(clippy::too_many_arguments)]
fn verify(
    src_path: &str,
    shard: &str,
    cfg: &tempura_engine::config::ModelConfig,
    plan: &tempura_engine::tp::NemoTpDims,
    kinds: &[tempura_engine::config::LayerKind],
    kept: &[Out],
    n_experts_global: usize,
) {
    use tempura_engine::gguf_loader::GgufLoader;
    use tempura_engine::weights::QuantizedWeights;

    // The served BYTES of a tensor (f32 values as LE bits — the
    // dequantized classes compare bit-for-bit against each other).
    // Q4K/Q6K ride their OWN maps (get_q4k/get_q6k — the round-27 loader
    // split), not get_typed: the Q6KTRUNK official-class source
    // (#50 R8) carries a Q6_K trunk, and its shards must verify through
    // this path (the raw stage-1 comparison is dtype-blind; the loader
    // stages need every registry accessor).
    fn sq_bytes(qw: &QuantizedWeights, engine: &str) -> Vec<u8> {
        qw.get_typed(engine)
            .map(|(_dt, b)| b.to_vec())
            .or_else(|| qw.get_bf16(engine).map(|b| b.to_vec()))
            .or_else(|| qw.get_f16(engine).map(|b| b.to_vec()))
            .or_else(|| qw.get_q4k(engine).map(|b| b.to_vec()))
            .or_else(|| qw.get_q6k(engine).map(|b| b.to_vec()))
            .or_else(|| {
                qw.get_f32(engine).map(|v| {
                    let mut b = Vec::with_capacity(v.len() * 4);
                    for x in v {
                        b.extend_from_slice(&x.to_bits().to_le_bytes());
                    }
                    b
                })
            })
            // R8: the q4k/q6k typed accessors — the same chain gap as the
            // loader-path serve check (the official-class Q6K trunk).
            .or_else(|| qw.get_q6k(engine).map(|b| b.to_vec()))
            .or_else(|| qw.get_q4k(engine).map(|b| b.to_vec()))
            .unwrap_or_else(|| panic!("unserved tensor {engine}"))
    }

    // -- 1. RAW byte-equality: shard file vs source files --------------
    let files = split_shards(src_path);
    let files: Vec<String> = if files.is_empty() {
        vec![src_path.to_string()]
    } else {
        files
    };
    let mut src_shards: Vec<ParsedShard> = Vec::with_capacity(files.len());
    let mut src_idx: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();
    for (si, f) in files.iter().enumerate() {
        let file = std::fs::File::open(f).unwrap();
        let mm = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        let p = parse_shard(mm);
        for (ti, t) in p.infos.iter().enumerate() {
            src_idx.insert(t.name.clone(), (si, ti));
        }
        src_shards.push(p);
    }
    // The source tensor behind a kept output: per-expert kept names map
    // back to the FUSED source tensor (the official convert fuses).
    let src_key_of = |name: &str| -> String {
        if let Some(i) = name.find("_exps.") {
            format!("{}_exps.weight", &name[..i])
        } else {
            name.to_string()
        }
    };

    let shard_file = std::fs::File::open(shard).unwrap();
    let shard_mm = unsafe { memmap2::Mmap::map(&shard_file) }.unwrap();
    let shard_parsed = parse_shard(shard_mm);
    let mut shard_by_name: std::collections::HashMap<&str, &ShardInfo> = shard_parsed
        .infos
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();

    let (elo, ehi) = (plan.ep_lo, plan.ep_lo + plan.ep_len);
    let mut n_repl = 0usize;
    let mut n_sliced = 0usize;
    let mut n_ep = 0usize;
    let mut cmp_bytes = 0u64;
    for out in kept {
        let (ssi, sti) = src_idx[&src_key_of(&out.name)];
        let st = &src_shards[ssi].infos[sti];
        let src: &[u8] = &src_shards[ssi].bytes[st.src.1..st.src.1 + st.bytes];
        let st_info = shard_by_name
            .remove(out.name.as_str())
            .unwrap_or_else(|| panic!("shard missing tensor {}", out.name));
        let sb_full: &[u8] = &shard_parsed.bytes[st_info.src.1..st_info.src.1 + st_info.bytes];
        let logical = logical_bytes(&out.dims, out.dtype);
        assert!(
            sb_full.len() >= logical,
            "{}: shard extent {} < logical {}",
            out.name,
            sb_full.len(),
            logical
        );
        let sb = &sb_full[..logical];
        assert_eq!(st_info.dtype, st.dtype, "{}: dtype", out.name);
        assert_eq!(st_info.dims, out.dims, "{}: dims", out.name);

        let engine = nemo_engine(out);
        if let Some(exp) = expert_id_of(&engine) {
            // EP: the whole per-expert tensor == the source's expert part
            assert!(exp >= elo && exp < ehi, "FOREIGN expert {}", out.name);
            let part = st.bytes / n_experts_global;
            assert_eq!(sb.len(), part, "{}: expert part size", out.name);
            assert_eq!(
                sb,
                &src[exp * part..(exp + 1) * part],
                "{}: EP bytes must be bit-exact",
                out.name
            );
            n_ep += 1;
            cmp_bytes += sb.len() as u64;
            continue;
        }
        match plan.slice(&out.name, kinds) {
            None => {
                let src_logical = logical_bytes(&st.dims, st.dtype);
                assert_eq!(
                    sb,
                    &src[..src_logical],
                    "{}: replicated bytes must be bit-exact",
                    out.name
                );
                n_repl += 1;
                cmp_bytes += sb.len() as u64;
            }
            Some(sl) => {
                let dim_idx = if sl.flat { 0 } else { 1 };
                let src_len = st.dims[dim_idx] as usize;
                assert!(
                    st.bytes.is_multiple_of(src_len),
                    "{}: source not divisible",
                    out.name
                );
                let unit = st.bytes / src_len;
                assert_eq!(logical, sl.out_len * unit, "{}: assembled size", out.name);
                let mut off = 0usize;
                for (lo, rows) in &sl.ranges {
                    let len = rows * unit;
                    if len == 0 {
                        continue; // the empty-window case
                    }
                    assert_eq!(
                        &sb[off..off + len],
                        &src[lo * unit..lo * unit + len],
                        "{}: window range ({lo}, {rows}) must be bit-exact",
                        out.name
                    );
                    off += len;
                }
                assert!(
                    sb[off..].iter().all(|&b| b == 0),
                    "{}: pad suffix must be all-zero",
                    out.name
                );
                assert_eq!(
                    off + sl.pad_rows * unit,
                    logical,
                    "{}: pad extent",
                    out.name
                );
                n_sliced += 1;
                cmp_bytes += sb.len() as u64;
            }
        }
    }
    // nothing foreign, nothing dropped: every shard tensor was consumed,
    // and every source tensor is accounted for
    assert!(
        shard_by_name.is_empty(),
        "shard carries EXTRA tensors: {:?}",
        shard_by_name.keys().take(4).collect::<Vec<_>>()
    );
    let mut kept_names: std::collections::HashSet<&str> =
        kept.iter().map(|o| o.name.as_str()).collect();
    let mut n_foreign = 0usize;
    for p in src_shards.iter() {
        for t in p.infos.iter() {
            if kept_names.remove(t.name.as_str()) {
                continue;
            }
            if let Some((blk, proj, n_e)) = fused_experts_nemo(&t.name, &t.dims) {
                // the fused tensor's kept parts carry per-expert names —
                // consume exactly the rank's block
                assert!(t.bytes % n_e == 0, "fused {} not expert-divisible", t.name);
                for e in elo..ehi {
                    let name = format!("blk.{blk}.{proj}_exps.{e}.weight");
                    assert!(
                        kept_names.remove(name.as_str()),
                        "kept per-expert {name} absent from the source fused {}",
                        t.name
                    );
                }
                continue;
            }
            if expert_id_of(&t.name).is_some() {
                n_foreign += 1; // a pre-split foreign expert (defensive arm)
                continue;
            }
            panic!("source tensor {} missing from the shard", t.name);
        }
    }
    assert!(kept_names.is_empty(), "kept tensors absent from the source");
    println!(
        "EXPORT-VERIFY rank {rank}: RAW — {n_repl} replicated + {n_sliced} windowed + {n_ep} EP \
         tensors bit-exact vs the source ({cmp} B compared, {n_foreign} foreign experts skipped)",
        rank = plan.base.rank,
        cmp = cmp_bytes,
    );
    drop(shard_parsed); // release the raw-shard mmap before the loader's

    // -- 2. LOADER PATH: the ordinary load + the rank-local config -----
    let sh = GgufLoader::from_file_quantized(Path::new(shard))
        .expect("shard loads through the ordinary path");
    {
        let nx = sh
            .config
            .nemochonk
            .as_ref()
            .expect("shard config nemochonk");
        assert_eq!(nx.gdp_groups, plan.gdp_len, "rank-local gdp_groups");
        assert_eq!(nx.gdp_inner, 64 * plan.gdp_len, "rank-local gdp_inner");
        assert_eq!(nx.gdp_dt_rank, plan.gdp_len, "rank-local dt_rank");
        assert_eq!(nx.mqa_heads, plan.base.heads_loc, "rank-local mqa_heads");
        assert_eq!(sh.config.num_attention_heads, plan.base.heads_loc);
        assert_eq!(nx.n_experts, n_experts_global, "routing stays global");
        assert_eq!(
            sh.config.vocab_size,
            plan.vocab_global(),
            "vocab stays global"
        );
        assert_eq!(sh.config.num_layers, cfg.num_layers);
    }
    let sq = sh.to_quantized_weights();
    let mut n_served = 0usize;
    for out in kept {
        let engine = nemo_engine(out);
        let logical = logical_bytes(&out.dims, out.dtype);
        // R8: the chain must include the q4k/q6k typed accessors — the
        // R7b loader fix routes those types to get_q4k/get_q6k, NEVER
        // get_typed ("Q4K/Q6K shards ride get_q4k/get_q6k, not
        // get_typed"). The GGUF-class shards carry no Q6K so the gap
        // was invisible; the official-class Q6K trunk exposed it as a
        // false "missing served tensor" on o_proj.
        let served_len = sq
            .get_typed(&engine)
            .map(|(_dt, b)| b.len())
            .or_else(|| sq.get_bf16(&engine).map(|b| b.len()))
            .or_else(|| sq.get_f16(&engine).map(|b| b.len()))
            .or_else(|| sq.get_q4k(&engine).map(|b| b.len()))
            .or_else(|| sq.get_q6k(&engine).map(|b| b.len()))
            .or_else(|| sq.get_f32(&engine).map(|v| v.len() * 4))
            .or_else(|| sq.get_q6k(&engine).map(|b| b.len()))
            .or_else(|| sq.get_q4k(&engine).map(|b| b.len()))
            .unwrap_or_else(|| panic!("shard missing served tensor {engine} ({})", out.name));
        assert!(
            served_len >= logical,
            "{engine}: served {served_len} < logical {logical}"
        );
        n_served += 1;
    }
    for name in sq.all_typed_names() {
        if let Some(exp) = expert_id_of(&name) {
            assert!(
                exp >= elo && exp < ehi,
                "shard serves FOREIGN expert tensor {name}"
            );
        }
    }
    println!(
        "EXPORT-VERIFY rank {rank}: LOADER PATH — ordinary load OK, rank-local config OK, \
         {n_served} tensors served, no foreign experts",
        rank = plan.base.rank,
    );

    // -- 3. BOTH SIDES (single-file source): loader-vs-loader -----------
    if files.len() == 1 {
        let full = GgufLoader::from_file_quantized(Path::new(&files[0]))
            .expect("full loads through the ordinary path");
        let fq = full.to_quantized_weights();
        let mut n_full = 0usize;
        for out in kept {
            let engine = nemo_engine(out);
            let fbytes = sq_bytes(&fq, &engine);
            let sbytes = sq_bytes(&sq, &engine);
            if expert_id_of(&engine).is_some() {
                // per-expert: both loaders serve the source's expert part
                // (the full model's own fused split produces the same
                // pre-split names the shard carries)
                assert_eq!(sbytes, fbytes, "{engine}: EP loader-vs-loader");
            } else if let Some(sl) = plan.slice(&out.name, kinds) {
                // windowed: the full model's served form sliced to the
                // window == the shard's served form (loader-vs-loader,
                // dequants cancel)
                let (ssi, sti) = src_idx[&src_key_of(&out.name)];
                let st = &src_shards[ssi].infos[sti];
                let dim_idx = if sl.flat { 0 } else { 1 };
                let src_len = st.dims[dim_idx] as usize;
                assert!(
                    fbytes.len().is_multiple_of(src_len),
                    "{engine}: full served form not divisible"
                );
                let unit = fbytes.len() / src_len;
                // >= not ==: the loader computes a tensor's served
                // length from ADJACENT OFFSETS, so the exporter's 32-B
                // inter-tensor alignment padding rides inside the slice
                // (the Q6K rows are 4,620 B — mod 32 = 4; the Q8_0 rows
                // the R7b surface ran were 32-divisible so the padding
                // never appeared). The CONTENT compare below is the
                // gate; this is the preflight.
                assert!(
                    sbytes.len() >= sl.out_len * unit,
                    "{engine}: shard served form vs the plan ({} < {})",
                    sbytes.len(),
                    sl.out_len * unit
                );
                let mut off = 0usize;
                for (lo, rows) in &sl.ranges {
                    let len = rows * unit;
                    if len == 0 {
                        continue;
                    }
                    assert_eq!(
                        &sbytes[off..off + len],
                        &fbytes[lo * unit..lo * unit + len],
                        "{engine}: window range ({lo}, {rows}) loader-vs-loader"
                    );
                    off += len;
                }
                // The pads region is THE TENSOR'S OWN tail (sl.pad_rows x
                // unit) — bounded, because the loader's adjacent-offset
                // length carries the NEXT tensor's alignment gap inside
                // sbytes (the +24 class at Q6K's 4620-B rows), and that
                // gap is not this tensor's business. The RAW stage
                // already proved the file-level pads zero.
                // FORM TOLERANCE: the served form may be the loader's
                // F32 DEQUANT (the embed's keep_raw class) — a zero
                // Q6_K block dequants to -0.0 (0x80000000: the (q-32)
                // offset times d=0), which is a legitimate zero-value
                // pad. Accept +0.0 and -0.0 words; raw-quant zero pads
                // are all-zero bytes (a subset).
                let pad_len = sl.pad_rows * unit;
                let pad_region = &sbytes[off..(off + pad_len).min(sbytes.len())];
                assert_eq!(
                    pad_region.len() % 4,
                    0,
                    "{engine}: pad region not word-aligned"
                );
                for (wi, w) in pad_region.as_chunks::<4>().0.iter().enumerate() {
                    let bits = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                    if bits != 0 && bits != 0x8000_0000 {
                        panic!(
                            "{engine}: pads zero (loader) — word {wi} bits {bits:#x} (region {pad_len} B, unit {unit})"
                        );
                    }
                }
            } else {
                // replicated: full equality of the served forms
                assert_eq!(sbytes, fbytes, "{engine}: replicated loader-vs-loader");
            }
            n_full += 1;
        }
        println!(
            "EXPORT-VERIFY rank {rank}: BOTH SIDES — the full model's loader path cross-checked \
             on {n_full} tensors (loader-vs-loader)",
            rank = plan.base.rank,
        );
    } else {
        println!(
            "EXPORT-VERIFY rank {rank}: full-model loader load SKIPPED — the split source \
             ({n} shards) exceeds RAM for a merged load; stages 1+2 carry the gate",
            rank = plan.base.rank,
            n = files.len(),
        );
    }
}

/// The engine name for a kept physical tensor (the loader's own mapping,
/// exposed through tp::nemo_engine_name — fail-closed on drift).
fn nemo_engine(out: &Out) -> String {
    tempura_engine::tp::nemo_engine_name(&out.name)
        .unwrap_or_else(|| panic!("unmapped physical name {} (drift — fail closed)", out.name))
}
