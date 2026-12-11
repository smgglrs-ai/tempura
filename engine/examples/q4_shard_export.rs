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
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args { input: String::new(), world: 3, rank: 0, out: String::new(), verify: false, dump: false, dump_filter: None, compare: None };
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
        0 | 1 | 7 => *o += 1,               // u8, i8, bool
        2 | 3 => *o += 2,                    // u16, i16
        4 | 5 | 6 => *o += 4,                // u32, i32, f32
        10 | 11 | 12 => *o += 8,             // u64, i64, f64
        8 => {                               // string
            rd_str(b, o);
        }
        9 => {                               // array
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
        infos.push(ShardInfo { name, dims, dtype, bytes: 0, src: (0, 0) });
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
    let Some(stem) = fname.strip_suffix(".gguf") else { return vec![] };
    let Some(of_idx) = stem.rfind("-of-") else { return vec![] };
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
    let files: Vec<String> = if files.is_empty() { vec![a.input.clone()] } else { files };
    eprintln!("source shards: {:?}", files);

    // the n_experts from the config (shard 1's KV is complete)
    let n_experts = {
        let g = tempura_engine::gguf_loader::GgufLoader::from_file_quantized(
            Path::new(files.first().unwrap()),
        )
        .expect("parse source (config)");
        println!(
            "source: arch={:?} layers={} h={} n_experts={} k={}",
            g.config.architecture,
            g.config.num_layers,
            g.config.hidden_size,
            g.config.n_experts,
            g.config.n_experts_used
        );
        g.config.n_experts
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
                    if shown > 2000 { break 'outer; }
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
    }
    let mut kept: Vec<Out> = Vec::new();
    for (si, f) in files.iter().enumerate() {
        let file = std::fs::File::open(f).expect("open shard");
        let mm = unsafe { memmap2::Mmap::map(&file) }.expect("mmap shard");
        let p = parse_shard(mm);
        for t in p.infos.iter() {
            total_infos += 1;
            if let Some((blk, proj, n_e)) = fused_experts(&t.name, &t.dims) {
                assert!(t.bytes % n_e == 0, "fused tensor not expert-divisible: {}", t.name);
                let part = t.bytes / n_e;
                for e in elo..ehi {
                    kept.push(Out {
                        name: format!("blk.{blk}.{proj}_exps.{e}.weight"),
                        dims: vec![t.dims[0], t.dims[1]],
                        dtype: t.dtype,
                        bytes: part,
                        src: (si, t.src.1 + e * part),
                    });
                }
                continue;
            }
            let keep = match expert_id_of(&t.name) {
                Some(e) => e >= elo && e < ehi,
                None => true,
            };
            if keep {
                kept.push(Out {
                    name: t.name.clone(),
                    dims: t.dims.clone(),
                    dtype: t.dtype,
                    bytes: t.bytes,
                    src: t.src,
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
    let kv_bytes: Vec<u8> = {
        // shard 1's entire metadata section, verbatim
        let b: &[u8] = &shards[0].bytes;
        let mut o = 0usize;
        assert_eq!(rd_u32(b, &mut o), GGUF_MAGIC);
        rd_u32(b, &mut o);
        let _n_tensors = rd_u64(b, &mut o);
        let n_kv = rd_u64(b, &mut o) as usize;
        let kv_start = o;
        for _ in 0..n_kv {
            rd_str(b, &mut o);
            let t = rd_u32(b, &mut o);
            skip_value(b, &mut o, t);
        }
        b[kv_start..o].to_vec()
    };
    let n_kv: u64 = {
        // header: [magic u32][version u32][tensor_count u64][kv_count u64]
        let b: &[u8] = &shards[0].bytes;
        u64::from_le_bytes(b[16..24].try_into().unwrap())
    };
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
    while hdr.len() % ALIGNMENT != 0 {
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
        let src: &[u8] = &shards[t.src.0].bytes[abs..abs + len];
        // stream in 64 MiB chunks (write_all on huge slices is fine, but
        // keep the mmap read window bounded)
        let mut off = 0usize;
        while off < len {
            let n = (len - off).min(64 << 20);
            f.write_all(&src[off..off + n]).expect("write tensor data");
            off += n;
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
        verify(&a.input, &a.out, n_experts, a.rank, a.world);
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
    let b_files: Vec<String> = if b_files.is_empty() { vec![b_path.to_string()] } else { b_files };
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
    println!("A: {} physical tensors; B: {}", a_infos.len(), b_infos.len());
    a_infos.sort_by(|x, y| x.0.cmp(&y.0));
    b_infos.sort_by(|x, y| x.0.cmp(&y.0));
    assert_eq!(a_infos.len(), b_infos.len(), "physical tensor count mismatch");
    let mut cmp_bytes = 0u64;
    for ((an, ad, adt, ab), (bn, bd, bdt, bb)) in a_infos.iter().zip(&b_infos) {
        assert_eq!(an, bn, "tensor name mismatch: {an} vs {bn}");
        assert_eq!(ad, bd, "{an}: dims {ad:?} vs {bd:?}");
        assert_eq!(adt, bdt, "{an}: dtype {adt} vs {bdt}");
        assert_eq!(ab.len(), bb.len(), "{an}: byte len {} vs {}", ab.len(), bb.len());
        assert_eq!(ab, bb, "{an}: RAW BYTES DIFFER");
        cmp_bytes += ab.len() as u64;
    }
    println!(
        "MODELS-IDENTICAL: {cmp_bytes} B across {} physical tensors, bit-exact",
        a_infos.len()
    );
}

fn verify(src: &str, shard: &str, n_experts: usize, rank: u32, world: u32) {    use tempura_engine::gguf_loader::GgufLoader;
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
    for name in fq.all_typed_names() {
        match expert_id_of(&name) {
            Some(exp) if !(exp >= elo && exp < ehi) => continue, // foreign
            _ => {}
        }
        let (fdt, fb) = fq.get_typed(&name).unwrap_or_else(|| panic!("full typed {name}"));
        match sq.get_typed(&name) {
            Some((sdt, sb)) => {
                assert_eq!(fdt, sdt, "{name}: dtype");
                assert_eq!(fb, sb, "{name}: typed bytes must be bit-exact");
                n_typed += 1;
            }
            None => panic!("shard missing typed tensor {name}"),
        }
    }
    for name in fq.f32_tensor_names() {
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
