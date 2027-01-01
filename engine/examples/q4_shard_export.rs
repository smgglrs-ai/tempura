//! q4_shard_export — the EP per-rank shard writer (round 29).
//!
//! Production EP never ships a full MoE model to every node; this tool
//! writes each rank's EXPERT SHARD as its own loadable GGUF: the rank's
//! block of experts (block placement — `tp_ring::alltoall::expert_block`)
//! plus every replicated tensor (attention/GDN/HC/PLE/router/shared
//! expert). It splices at the RAW FILE level (the metadata section copied
//! verbatim from shard 1, the kept tensor infos rewritten with fresh
//! offsets, the raw quantized bytes copied extent-for-extent) — no
//! dequant/requant, no format drift; the shard loads through the ordinary
//! `GgufLoader::from_file_quantized` path. Handles SINGLE-GGUF and
//! SPLIT (`prefix-NNNNN-of-MMMMM.gguf`) inputs alike (split inputs are
//! the canonical Qwen4-35B-A3B-UD-Q4_K_M: ~17.6k per-expert tensors —
//! the merged `model.gguf` variant FUSES experts into per-layer tensors
//! and cannot be expert-sliced by name; the split form is required).
//!
//! `--verify` gates the export the way the round demands: shard-vs-full
//! equality ON THE LOADER PATH (both loaded mmap-typed, every replicated
//! + owned tensor bit-exact, every foreign expert ABSENT).
//!
//! Usage:
//!   q4_shard_export --in model.gguf --world 3 --rank R --out shard.gguf [--verify]
use std::io::Write as _;
use std::path::Path;

/// The per-expert id of a PHYSICAL tensor name, handling both the
/// PRE-SPLIT form (`...ffn_{gate,up,down}_exps.{e}.weight` — GLOBAL id)
/// and no id for non-expert tensors. Returns None for non-expert names.
/// (The qwen4 GGUF "mlp.experts.{e}." naming lives in the WEIGHTS-MAP
/// namespace; the physical GGUF names follow llama.cpp's deepseek fused
/// convention — both map to `mlp.experts.{e}.{proj}` on load.)
fn expert_id_of(name: &str) -> Option<usize> {
    // physical GGUF form: `...ffn_{proj}_exps.{e}.weight`
    if let Some(i) = name.find("_exps.") {
        let e = name[i + "_exps.".len()..].strip_suffix(".weight")?;
        return e.parse().ok();
    }
    // weights-map form: `...mlp.experts.{e}.{proj}_proj.weight`
    if let Some(i) = name.find(".mlp.experts.") {
        let e = name[i + ".mlp.experts.".len()..].split('.').next()?;
        return e.parse().ok();
    }
    None
}

/// A fused expert tensor (`blk.N.ffn_{gate,up,down}_exps.weight`,
/// dims [.., .., n_experts], expert-major byte parts)?
fn fused_experts(name: &str, dims: &[u64]) -> Option<(String, &'static str, usize)> {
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

struct Args {
    input: String,
    world: u32,
    rank: u32,
    out: String,
    verify: bool,
    dump: bool,
    dump_filter: Option<String>,
    compare: Option<String>,
    /// ROUND 30: the COMPOSED TP+EP shard — the round-29 expert block
    /// PLUS the qwen4-composed TP windows (attn q|gate/k/v channels,
    /// embedding/lm_head vocab rows, the PLE table's uniform rows).
    tp: bool,
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        input: String::new(),
        world: 3,
        rank: 0,
        out: String::new(),
        verify: false,
        dump: false,
        dump_filter: None,
        compare: None,
        tp: false,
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
            "--tp" => a.tp = true,
            "--compare" => a.compare = Some(take(&mut i)),
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    assert!(!a.input.is_empty(), "need --in");
    if !a.dump && a.compare.is_none() {
        assert!(!a.out.is_empty(), "need --out (or --dump/--compare)");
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
            // string
            rd_str(b, o);
        }
        9 => {
            // array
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

/// ROUND 30 — the composed TP+EP slice plan for one rank (the SAME
/// window derivation the forward validates: engine
/// `validate_qwen4_composed_tp_ep` + `stamp_rank_composed`; the tool
/// re-derives it from the loader's config so tool and forward cannot
/// drift). All slices are along the tensor's ne1 (the output-channel /
/// vocab / hash-row dim — the fast dim ne0 is the contraction, whose
/// quantized blocks stay intact for every ggml type).
#[derive(Clone, Copy)]
struct TpPlan {
    rank: u32,
    world: u32,
    /// fused attn_q channels per rank (2 * heads_loc * head_dim)
    q_env: usize,
    /// real q channels globally (2 * n_heads * head_dim)
    q_global: usize,
    /// attn_k/v channels per rank (kv_heads_loc * head_dim)
    kv_env: usize,
    kv_global: usize,
    /// vocab rows per rank (padded uniform V'/world)
    vocab_loc: usize,
    vocab_global: usize,
    /// PLE hash rows per rank (uniform; must divide exactly)
    ple_loc: usize,
    ple_global: usize,
    ple_row_elems: usize,
}

impl TpPlan {
    /// The ne1 (row/channel) slice for `name`: `(lo, env, real)` — the
    /// rank's envelope starts at global channel `lo`, holds `env`
    /// channels (uniform across ranks; the loader sees the padded
    /// envelope), of which `real` are copied from the source (the pad
    /// suffix is ZERO — all-zero ggml blocks dequantize to exact zeros,
    /// the round-28 convention; an EMPTY window has real == 0).
    fn slice(&self, name: &str) -> Option<(usize, usize, usize)> {
        let r = self.rank as usize;
        let real_of = |lo: usize, env: usize, global: usize| env.min(global.saturating_sub(lo));
        // BOTH namespaces: the export loop matches PHYSICAL GGUF names,
        // the loader-path verify matches ENGINE names — one matcher
        // keeps the two from drifting.
        if name.ends_with(".attn_q.weight") || name.ends_with(".self_attn.q_proj.weight") {
            let lo = r * self.q_env;
            Some((lo, self.q_env, real_of(lo, self.q_env, self.q_global)))
        } else if name.ends_with(".attn_k.weight")
            || name.ends_with(".self_attn.k_proj.weight")
            || name.ends_with(".attn_v.weight")
            || name.ends_with(".self_attn.v_proj.weight")
        {
            let lo = r * self.kv_env;
            Some((lo, self.kv_env, real_of(lo, self.kv_env, self.kv_global)))
        } else if name == "token_embd.weight" || name == "model.embed_tokens.weight" {
            let lo = r * self.vocab_loc;
            Some((
                lo,
                self.vocab_loc,
                real_of(lo, self.vocab_loc, self.vocab_global),
            ))
        } else if name == "output.weight" || name == "lm_head.weight" {
            let lo = r * self.vocab_loc;
            Some((
                lo,
                self.vocab_loc,
                real_of(lo, self.vocab_loc, self.vocab_global),
            ))
        } else if name == "per_layer_token_embd.weight"
            || name == "model.per_layer_token_embd.weight"
        {
            let lo = r * self.ple_loc;
            if self.ple_global == 0 {
                return None; // no PLE table in this model
            }
            if !self.ple_global.is_multiple_of(self.world as usize) {
                panic!(
                    "--tp: the PLE hash table ({} rows) must divide by world",
                    self.ple_global
                );
            }
            Some((lo, self.ple_loc, self.ple_loc))
        } else {
            None
        }
    }
}

fn tp_plan_from_config(
    cfg: &tempura_engine::config::ModelConfig,
    rank: u32,
    world: u32,
    ple_rows: Option<usize>,
    ple_row_elems: usize,
) -> TpPlan {
    let dims = tempura_engine::tp::stamp_rank_composed(
        tempura_engine::tp::validate_qwen4_composed_tp_ep(cfg, world)
            .unwrap_or_else(|e| panic!("--tp: composed validation failed: {e}")),
        cfg,
        tempura_engine::tp::TpShard::new(rank, world),
    )
    .unwrap_or_else(|e| panic!("--tp: rank stamp failed: {e}"));
    let hd = cfg.head_dim;
    let ple_global = ple_rows.unwrap_or(0);
    let ple_loc = if world > 1 {
        ple_global / world as usize
    } else {
        ple_global
    };
    TpPlan {
        rank,
        world,
        q_env: 2 * dims.heads_loc * hd,
        q_global: 2 * cfg.num_attention_heads * hd,
        kv_env: dims.kv_heads_loc * hd,
        kv_global: cfg.num_kv_heads * hd,
        vocab_loc: dims.vocab_loc,
        vocab_global: cfg.vocab_size,
        ple_loc,
        ple_global,
        ple_row_elems,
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

fn main() {
    let a = parse_args();
    let files = split_shards(&a.input);
    let files: Vec<String> = if files.is_empty() {
        vec![a.input.clone()]
    } else {
        files
    };
    eprintln!("source shards: {:?}", files);

    // the n_experts from the config (shard 1's KV is complete)
    let (n_experts, mut cfg) = {
        let g = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(Path::new(
            files.first().unwrap(),
        ))
        .expect("parse source (config)");
        println!(
            "source: arch={:?} layers={} h={} n_experts={} k={}",
            g.config.architecture,
            g.config.num_layers,
            g.config.hidden_size,
            g.config.n_experts,
            g.config.n_experts_used
        );
        (g.config.n_experts, g.config.clone())
    };
    // ROUND 30: the composed TP plan (validated against the ENGINE's
    // own composed validation — tool and forward cannot drift). The
    // PLE hash-row count comes from the physical tensor (shard 1).
    let tp_plan = if a.tp {
        // the standing round-29 pin: all EP/composed arms run f32 KV
        // (ep_gate clears the same flag at load).
        cfg.use_f16_kv = false;
        let (ple_rows, ple_row_elems, q_ne1) = {
            let file = std::fs::File::open(files.first().unwrap()).unwrap();
            let mm = unsafe { memmap2::Mmap::map(&file) }.unwrap();
            let p = parse_shard(mm);
            let ple = p
                .infos
                .iter()
                .find(|t| t.name == "per_layer_token_embd.weight")
                .map(|t| (t.dims[1] as usize, t.dims[0] as usize))
                .unwrap_or((0, 0));
            let q_ne1 = p
                .infos
                .iter()
                .find(|t| t.name.ends_with(".attn_q.weight"))
                .map(|t| t.dims[1] as usize);
            (ple.0, ple.1, q_ne1)
        };
        let plan = tp_plan_from_config(&cfg, a.rank, a.world, Some(ple_rows), ple_row_elems);
        if let Some(q_ne1) = q_ne1 {
            assert_eq!(
                q_ne1, plan.q_global,
                "--tp: attn_q dims disagree with the config's head geometry"
            );
        }
        println!(
            "--tp composed rank {}: q_env {} (global {}), kv_env {} (global {}), vocab_loc {} (V {}), ple rows {}/{}",
            a.rank, plan.q_env, plan.q_global, plan.kv_env, plan.kv_global, plan.vocab_loc, plan.vocab_global, plan.ple_loc, plan.ple_global
        );
        Some(plan)
    } else {
        None
    };
    let (elo, ehi) = tp_ring::alltoall::expert_block(n_experts, a.rank, a.world);
    println!("rank {} of {} owns experts [{elo}, {ehi})", a.rank, a.world);
    if let Some(other) = &a.compare {
        compare_models(&files, other);
        return;
    }
    if a.dump {
        let want = |name: &str| match &a.dump_filter {
            Some(f) => name.contains(f.as_str()),
            None => true,
        };
        let mut shown = 0;
        'outer: for (si, f) in files.iter().enumerate() {
            let file = std::fs::File::open(f).unwrap();
            let mm = unsafe { memmap2::Mmap::map(&file) }.unwrap();
            let p = parse_shard(mm);
            for t in p.infos.iter() {
                if want(&t.name) && (t.name.contains("_exps.weight") || shown < 600) {
                    println!("{} {} dims={:?} bytes={}", si, t.name, t.dims, t.bytes);
                    shown += 1;
                    if shown > 2000 {
                        break 'outer;
                    }
                }
            }
        }
        return;
    }

    // parse every shard (mmap); build the kept EMIT list with fused-expert
    // expansion (rank block only)
    let mut shards: Vec<ParsedShard> = Vec::with_capacity(files.len());
    let mut total_infos = 0usize;
    #[derive(Clone)]
    struct Out {
        name: String,
        dims: Vec<u64>,
        dtype: u32,
        bytes: usize,
        src: (usize, usize),
        /// ROUND 30: the ZERO-PAD tail within `bytes` (the padded
        /// envelope's suffix — all-zero ggml blocks; `bytes - pad` is
        /// the copied-from-source extent, an EMPTY window copies 0).
        pad: usize,
    }
    let mut kept: Vec<Out> = Vec::new();
    for (si, f) in files.iter().enumerate() {
        let file = std::fs::File::open(f).expect("open shard");
        let mm = unsafe { memmap2::Mmap::map(&file) }.expect("mmap shard");
        let p = parse_shard(mm);
        for t in p.infos.iter() {
            total_infos += 1;
            if let Some((blk, proj, n_e)) = fused_experts(&t.name, &t.dims) {
                assert!(
                    t.bytes % n_e == 0,
                    "fused tensor not expert-divisible: {}",
                    t.name
                );
                let part = t.bytes / n_e;
                for e in elo..ehi {
                    kept.push(Out {
                        name: format!("blk.{blk}.{proj}_exps.{e}.weight"),
                        dims: vec![t.dims[0], t.dims[1]],
                        dtype: t.dtype,
                        bytes: part,
                        src: (si, t.src.1 + e * part),
                        pad: 0,
                    });
                }
                continue;
            }
            let keep = match expert_id_of(&t.name) {
                Some(e) => e >= elo && e < ehi,
                None => true,
            };
            if keep {
                // ROUND 30: the composed TP window along ne1 — the kept
                // tensor carries the rank's PADDED envelope (uniform
                // ne1 across ranks; the loader's typed_out_cols sees
                // it) with the real prefix copied and the pad suffix
                // zeroed.
                if let Some(plan) = &tp_plan {
                    if let Some((lo, env, real)) = plan.slice(&t.name) {
                        assert!(t.dims.len() >= 2, "--tp slice needs 2-D tensor: {}", t.name);
                        let ne1 = t.dims[1] as usize;
                        assert!(t.bytes % ne1 == 0, "ne1 not byte-divisible: {}", t.name);
                        let row_bytes = t.bytes / ne1;
                        kept.push(Out {
                            name: t.name.clone(),
                            dims: vec![t.dims[0], env as u64],
                            dtype: t.dtype,
                            bytes: env * row_bytes,
                            src: (si, t.src.1 + lo * row_bytes),
                            pad: (env - real) * row_bytes,
                        });
                        continue;
                    }
                }
                kept.push(Out {
                    name: t.name.clone(),
                    dims: t.dims.clone(),
                    dtype: t.dtype,
                    bytes: t.bytes,
                    src: t.src,
                    pad: 0,
                });
            }
        }
        shards.push(p);
    }
    println!(
        "{} physical tensors in source, emitting {} (fused experts expanded to the rank block [{elo},{ehi}))",
        total_infos,
        kept.len()
    );

    // layout
    let mut arch_str = String::new();
    let kv_bytes: Vec<u8> = {
        // shard 1's entire metadata section, verbatim (capturing the
        // arch string for the composed metadata stamps below)
        let b: &[u8] = &shards[0].bytes;
        let mut o = 0usize;
        assert_eq!(rd_u32(b, &mut o), GGUF_MAGIC);
        rd_u32(b, &mut o);
        let _n_tensors = rd_u64(b, &mut o);
        let n_kv = rd_u64(b, &mut o) as usize;
        let kv_start = o;
        for _ in 0..n_kv {
            let name = rd_str(b, &mut o);
            let t = rd_u32(b, &mut o);
            if name == "general.architecture" && t == 8 {
                arch_str = rd_str(b, &mut o);
                continue;
            }
            skip_value(b, &mut o, t);
        }
        b[kv_start..o].to_vec()
    };
    assert!(
        !arch_str.is_empty(),
        "--tp: no general.architecture in source metadata"
    );
    let mut kv_bytes = kv_bytes;
    let mut extra_kv: u64 = 0;
    if a.tp {
        // ROUND 30: mark the TP-sliced embedding — the loader's
        // `vocab_size_from_embed` heuristic would otherwise clobber the
        // (verbatim, correct) vocab_size metadata with the SLICE's row
        // count. One u32 KV: [name-len u64][name][type u32 = 4][u32 1].
        // AND stamp the explicit vocab_size: the qwen4exp GGUFs carry
        // NO `{arch}.vocab_size` key (the loader always derived vocab
        // from the embedding tensor); a sliced embedding needs the
        // number in metadata.
        const TP_EMBMark_KEY: &str = "tempura.tp.embedding_sliced";
        kv_bytes.extend_from_slice(&(TP_EMBMark_KEY.len() as u64).to_le_bytes());
        kv_bytes.extend_from_slice(TP_EMBMark_KEY.as_bytes());
        kv_bytes.extend_from_slice(&4u32.to_le_bytes());
        kv_bytes.extend_from_slice(&1u32.to_le_bytes());
        let vocab_key = format!("{arch_str}.vocab_size");
        kv_bytes.extend_from_slice(&(vocab_key.len() as u64).to_le_bytes());
        kv_bytes.extend_from_slice(vocab_key.as_bytes());
        kv_bytes.extend_from_slice(&4u32.to_le_bytes());
        kv_bytes.extend_from_slice(&(cfg.vocab_size as u32).to_le_bytes());
        extra_kv = 2;
    }
    let n_kv: u64 = {
        // header: [magic u32][version u32][tensor_count u64][kv_count u64]
        let b: &[u8] = &shards[0].bytes;
        u64::from_le_bytes(b[16..24].try_into().unwrap())
    } + extra_kv;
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

    // stream-write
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
        let (abs, len) = (t.src.1, t.bytes);
        // the pad tail writes ZERO bytes (never touches the source mmap;
        // an EMPTY window has real == 0 and reads nothing — its `abs`
        // may sit past the source tensor's extent by construction).
        let real = len - t.pad;
        let src: &[u8] = if real > 0 {
            &shards[t.src.0].bytes[abs..abs + real]
        } else {
            &[]
        };
        let mut off = 0usize;
        while off < real {
            let n = (real - off).min(64 << 20);
            f.write_all(&src[off..off + n]).expect("write tensor data");
            off += n;
        }
        if t.pad > 0 {
            let zeros = [0u8; 65536];
            let mut left = t.pad;
            while left > 0 {
                let n = left.min(zeros.len());
                f.write_all(&zeros[..n]).expect("write pad");
                left -= n;
            }
        }
        pos += len as u64;
    }
    println!(
        "wrote {}: {} tensors, {:.2} GiB (experts [{elo},{ehi}) of {n_experts}, world {})",
        a.out,
        kept.len(),
        pos as f64 / (1 << 30) as f64,
        a.world
    );
    drop(shards); // close mmaps
    drop(f);

    if a.verify {
        verify(&a.input, &a.out, n_experts, a.rank, a.world, tp_plan);
    }
}

/// RAW-level comparison of two full-model sources (e.g. the merged
/// single-file vs the canonical split): parse both (\--in and --compare,
/// either may be a split set), compare the physical tensor tables —
/// names, dims, dtypes, and the raw bytes — bit-exact. This proves the
/// two artifacts carry the SAME weights, letting the mono reference arm
/// run off one while EP runs off shards exported from the other.
fn compare_models(a_files: &[String], b_path: &str) {
    let b_files = split_shards(b_path);
    let b_files: Vec<String> = if b_files.is_empty() {
        vec![b_path.to_string()]
    } else {
        b_files
    };
    let mut a_infos: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    for f in a_files {
        let file = std::fs::File::open(f).expect("open A");
        let mm = unsafe { memmap2::Mmap::map(&file) }.expect("mmap A");
        let p = parse_shard(mm);
        for t in p.infos {
            let abs = t.src.1;
            a_infos.push((
                t.name,
                t.dims,
                t.dtype,
                p.bytes[abs..abs + t.bytes].to_vec(),
            ));
        }
    }
    let mut b_infos: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    for f in &b_files {
        let file = std::fs::File::open(f).expect("open B");
        let mm = unsafe { memmap2::Mmap::map(&file) }.expect("mmap B");
        let p = parse_shard(mm);
        for t in p.infos {
            let abs = t.src.1;
            b_infos.push((
                t.name,
                t.dims,
                t.dtype,
                p.bytes[abs..abs + t.bytes].to_vec(),
            ));
        }
    }
    println!(
        "A: {} physical tensors; B: {}",
        a_infos.len(),
        b_infos.len()
    );
    a_infos.sort_by(|x, y| x.0.cmp(&y.0));
    b_infos.sort_by(|x, y| x.0.cmp(&y.0));
    assert_eq!(
        a_infos.len(),
        b_infos.len(),
        "physical tensor count mismatch"
    );
    let mut cmp_bytes = 0u64;
    for ((an, ad, adt, ab), (bn, bd, bdt, bb)) in a_infos.iter().zip(&b_infos) {
        assert_eq!(an, bn, "tensor name mismatch: {an} vs {bn}");
        assert_eq!(ad, bd, "{an}: dims {ad:?} vs {bd:?}");
        assert_eq!(adt, bdt, "{an}: dtype {adt} vs {bdt}");
        assert_eq!(
            ab.len(),
            bb.len(),
            "{an}: byte len {} vs {}",
            ab.len(),
            bb.len()
        );
        assert_eq!(ab, bb, "{an}: RAW BYTES DIFFER");
        cmp_bytes += ab.len() as u64;
    }
    println!(
        "MODELS-IDENTICAL: {cmp_bytes} B across {} physical tensors, bit-exact",
        a_infos.len()
    );
}

fn verify(
    src: &str,
    shard: &str,
    n_experts: usize,
    rank: u32,
    world: u32,
    tp_plan: Option<TpPlan>,
) {
    use tempura_engine::gguf_loader::GgufLoader;
    let files = split_shards(src);
    let full = if files.is_empty() {
        GgufLoader::from_file_quantized(Path::new(src)).expect("load full")
    } else {
        GgufLoader::from_path_quantized(Path::new(files.first().unwrap()))
            .expect("load full (split)")
    };
    let sh = GgufLoader::from_file_quantized(Path::new(shard)).expect("load shard");
    let fq = full.to_quantized_weights();
    let sq = sh.to_quantized_weights();
    let (elo, ehi) = tp_ring::alltoall::expert_block(n_experts, rank, world);
    let mut n_typed = 0usize;
    let mut n_f32 = 0usize;
    // ROUND 30: the TP-window tensors — real prefix bit-exact vs the
    // source range, pad suffix ZERO, uniform padded envelope shape.
    let mut n_tp = 0usize;
    let mut tp_bytes = 0u64;
    if let Some(plan) = &tp_plan {
        for name in fq.all_typed_names() {
            let Some((lo, env, real)) = plan.slice(&name) else {
                continue;
            };
            let (fdt, fb) = fq
                .get_typed(&name)
                .unwrap_or_else(|| panic!("full typed {name}"));
            let (sdt, sb) = sq
                .get_typed(&name)
                .unwrap_or_else(|| panic!("shard missing typed tensor {name}"));
            assert_eq!(fdt, sdt, "{name}: dtype");
            // rB (bytes per ne1 row) recovered from the SHARD's padded
            // envelope: shard bytes == env * rB exactly.
            assert_eq!(sb.len() % env, 0, "{name}: shard bytes not env-divisible");
            let rB = sb.len() / env;
            assert_eq!(fb.len() % rB, 0, "{name}: full bytes not row-divisible");
            let real_bytes = real * rB;
            let src_off = lo * rB;
            assert!(
                src_off + real_bytes <= fb.len(),
                "{name}: slice range exceeds the full tensor"
            );
            assert_eq!(
                &sb[..real_bytes],
                &fb[src_off..src_off + real_bytes],
                "{name}: TP real prefix must be bit-exact vs the source range"
            );
            assert!(
                sb[real_bytes..].iter().all(|&b| b == 0),
                "{name}: TP pad suffix must be all-zero"
            );
            n_tp += 1;
            tp_bytes += sb.len() as u64;
        }
        println!(
            "EXPORT-VERIFY rank {rank}: {n_tp} TP-window tensors (real-prefix bit-exact, pads zero), {} B",
            tp_bytes
        );
    }
    for name in fq.all_typed_names() {
        if tp_plan
            .as_ref()
            .map(|p| p.slice(&name).is_some())
            .unwrap_or(false)
        {
            continue; // verified by the TP window block above
        }
        match expert_id_of(&name) {
            Some(exp) if !(exp >= elo && exp < ehi) => continue, // foreign
            _ => {}
        }
        let (fdt, fb) = fq
            .get_typed(&name)
            .unwrap_or_else(|| panic!("full typed {name}"));
        match sq.get_typed(&name) {
            Some((sdt, sb)) => {
                assert_eq!(fdt, sdt, "{name}: dtype");
                assert_eq!(fb, sb, "{name}: typed bytes must be bit-exact");
                n_typed += 1;
            }
            None => panic!("shard missing typed tensor {name}"),
        }
    }
    let mut n_tp_f32 = 0usize;
    for name in fq.f32_tensor_names() {
        if let Some((lo, env, real)) = tp_plan.as_ref().and_then(|p| p.slice(&name)) {
            // the f32 TP window (e.g. the 35B's embedding, which the
            // loader keeps f32): real prefix bit-exact + zero pads, rB
            // recovered from the shard's uniform envelope.
            let fb = fq.get_f32(&name).expect("full f32");
            let sb = sq
                .get_f32(&name)
                .unwrap_or_else(|| panic!("shard missing f32 tensor {name}"));
            assert_eq!(sb.len() % env, 0, "{name}: f32 shard not env-divisible");
            let rb = sb.len() / env;
            let real_n = real * rb;
            let src_off = lo * rb;
            assert!(
                src_off + real_n <= fb.len(),
                "{name}: f32 slice range exceeds the full tensor"
            );
            assert_eq!(
                &sb[..real_n],
                &fb[src_off..src_off + real_n],
                "{name}: f32 TP real prefix must be bit-exact"
            );
            assert!(
                sb[real_n..].iter().all(|&v| v == 0.0),
                "{name}: f32 TP pads must be 0.0"
            );
            n_tp_f32 += 1;
            continue;
        }
        match expert_id_of(&name) {
            Some(exp) if !(exp >= elo && exp < ehi) => continue,
            _ => {}
        }
        let fb = fq.get_f32(&name).expect("full f32");
        match sq.get_f32(&name) {
            Some(sb) => {
                assert_eq!(fb, sb, "{name}: f32");
                n_f32 += 1;
            }
            None => panic!("shard missing f32 tensor {name}"),
        }
    }
    if n_tp_f32 > 0 {
        println!("EXPORT-VERIFY rank {rank}: {n_tp_f32} f32 TP-window tensors (real-prefix bit-exact, pads zero)");
    }
    let mut n_mine = 0usize;
    for name in sq.all_typed_names() {
        if let Some(exp) = expert_id_of(&name) {
            assert!(
                exp >= elo && exp < ehi,
                "shard contains FOREIGN expert tensor {name}"
            );
            n_mine += 1;
        }
    }
    println!(
        "EXPORT-VERIFY rank {rank}: {n_typed} typed + {n_f32} f32 tensors bit-exact vs full; \
         shard holds {n_mine} expert tensors, all in block [{elo}, {ehi})"
    );
}
