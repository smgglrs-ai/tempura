//! q4_shard_export — the EP per-rank shard writer (round 29).
//!
//! Production EP never ships a full MoE model to every node; this tool
//! writes each rank's EXPERT SHARD as its own loadable GGUF: the rank's
//! block of experts (block placement — `tp_ring::alltoall::expert_block`)
//! plus every replicated tensor (attention/GDN/HC/PLE/router/shared
//! expert). It splices at the RAW FILE level (the KV section copied
//! verbatim, the kept tensor infos rewritten with fresh offsets, the raw
//! quantized bytes copied extent-for-extent) — no dequant/requant, no
//! format drift; the shard loads through the ordinary
//! `GgufLoader::from_file_quantized` path.
//!
//! `--verify` gates the export the way the round demands: shard-vs-full
//! equality ON THE LOADER PATH (both loaded mmap-typed, every replicated
//! + owned tensor bit-exact, every foreign expert ABSENT in the shard).
//!
//! Usage:
//!   q4_shard_export --in model.gguf --world 3 --rank R --out shard.gguf [--verify]
use std::path::Path;

fn expert_id_of(name: &str) -> Option<usize> {
    // "...mlp.experts.{e}.{gate,up,down}_proj.weight"
    let i = name.find(".mlp.experts.")?;
    let rest = &name[i + ".mlp.experts.".len()..];
    let e = rest.split('.').next()?;
    e.parse().ok()
}

struct Args {
    input: String,
    world: u32,
    rank: u32,
    out: String,
    verify: bool,
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args { input: String::new(), world: 3, rank: 0, out: String::new(), verify: false };
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--in" => a.input = argv[i + 1].clone(),
            "--world" => a.world = argv[i + 1].parse().unwrap(),
            "--rank" => a.rank = argv[i + 1].parse().unwrap(),
            "--out" => a.out = argv[i + 1].clone(),
            "--verify" => a.verify = true,
            other => panic!("unknown arg {other}"),
        }
        i += 2.min(argv.len() - i);
    }
    assert!(!a.input.is_empty() && !a.out.is_empty(), "need --in and --out");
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

/// GGUF value-type byte size (advances `o` past the value).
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

struct Info {
    name: String,
    dims: Vec<u64>,
    dtype: u32,
    offset: u64,
    bytes: usize,
}

fn main() {
    let a = parse_args();
    let (lo, hi) = tp_ring::alltoall::expert_block(usize::MAX, a.rank, a.world);
    let _ = (lo, hi);
    // block over n_experts: parsed below
    let src = std::fs::read(std::path::PathBuf::from(&a.input))
        .map_err(|e| format!("read {}: {e}", a.input))
        .unwrap_or_else(|e| panic!("{e}"));
    eprintln!("source {} loaded ({} B)", a.input, src.len());

    // header
    let mut o = 0usize;
    assert_eq!(rd_u32(&src, &mut o), GGUF_MAGIC, "not a gguf");
    let ver = rd_u32(&src, &mut o);
    assert_eq!(ver, 3, "gguf v3 only");
    let n_tensors = rd_u64(&src, &mut o) as usize;
    let n_kv = rd_u64(&src, &mut o) as usize;
    let kv_start = o;
    for _ in 0..n_kv {
        rd_str(&src, &mut o);
        let t = rd_u32(&src, &mut o);
        skip_value(&src, &mut o, t);
    }
    let kv_bytes = src[kv_start..o].to_vec();

    let mut infos = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = rd_str(&src, &mut o);
        let n_dims = rd_u32(&src, &mut o) as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(rd_u64(&src, &mut o));
        }
        let dtype = rd_u32(&src, &mut o);
        let offset = rd_u64(&src, &mut o);
        infos.push(Info { name, dims, dtype, offset, bytes: 0 });
    }
    let data_start = o.div_ceil(ALIGNMENT) * ALIGNMENT;
    // extents by offset adjacency (the loader's own robustness trick)
    let mut order: Vec<usize> = (0..infos.len()).collect();
    order.sort_by_key(|&i| infos[i].offset);
    for k in 0..order.len() {
        let idx = order[k];
        let end = if k + 1 < order.len() {
            infos[order[k + 1]].offset as usize
        } else {
            src.len() - data_start
        };
        infos[idx].bytes = end - infos[idx].offset as usize;
    }

    // n_experts (from the KV via the config parser)
    let gguf =
        tempura_engine::gguf_loader::GgufLoader::from_file_quantized(Path::new(&a.input))
            .expect("parse source (config)");
    let n_experts = gguf.config.n_experts;
    println!(
        "source: {} tensors, {} kv, n_experts={}, h={}",
        infos.len(),
        n_kv,
        n_experts,
        gguf.config.hidden_size
    );
    let (elo, ehi) = tp_ring::alltoall::expert_block(n_experts, a.rank, a.world);
    println!("rank {} of {} owns experts [{elo}, {ehi})", a.rank, a.world);

    // filter
    let kept: Vec<&Info> = infos
        .iter()
        .filter(|t| match expert_id_of(&t.name) {
            Some(e) => e >= elo && e < ehi,
            None => true,
        })
        .collect();
    let dropped = infos.len() - kept.len();
    // layout
    let mut rel = 0usize;
    let mut laid: Vec<(&Info, usize, usize)> = Vec::with_capacity(kept.len()); // (info, rel, src_abs)
    for t in &kept {
        let base = rel.div_ceil(ALIGNMENT) * ALIGNMENT;
        laid.push((t, base, data_start + t.offset as usize));
        rel = base + t.bytes;
    }
    let total_data = rel;

    // write
    let mut out: Vec<u8> = Vec::with_capacity(kv_bytes.len() + 64 * laid.len() + total_data);
    out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(laid.len() as u64).to_le_bytes());
    out.extend_from_slice(&(n_kv as u64).to_le_bytes());
    out.extend_from_slice(&kv_bytes);
    for (t, rel_off, _) in &laid {
        out.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        out.extend_from_slice(t.name.as_bytes());
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.dtype.to_le_bytes());
        out.extend_from_slice(&(*rel_off as u64).to_le_bytes());
    }
    // data_start in THIS file: aligned up from the end of the infos — the
    // loader's own formula (so its data_start == hdr_len here)
    while out.len() % ALIGNMENT != 0 {
        out.push(0);
    }
    let hdr_len = out.len();
    use std::io::Write as _;
    let mut f = std::fs::File::create(&a.out).expect("create out");
    f.write_all(&out).expect("write header");
    let mut pos = hdr_len as u64;
    let pad = [0u8; ALIGNMENT];
    for (t, rel_off, src_abs) in &laid {
        let want = hdr_len as u64 + *rel_off as u64;
        while pos < want {
            let n = (want - pos).min(ALIGNMENT as u64) as usize;
            f.write_all(&pad[..n]).unwrap();
            pos += n as u64;
        }
        f.write_all(&src[*src_abs..*src_abs + t.bytes])
            .expect("write tensor");
        pos += t.bytes as u64;
    }
    println!(
        "wrote {}: {} of {} tensors (dropped {} foreign-expert tensors), {:.2} GiB",
        a.out,
        laid.len(),
        infos.len(),
        dropped,
        pos as f64 / (1 << 30) as f64
    );
    drop(f);

    if a.verify {
        verify(&a.input, &a.out, n_experts, a.rank, a.world);
    }
}

fn verify(src: &str, shard: &str, n_experts: usize, rank: u32, world: u32) {
    use tempura_engine::gguf_loader::GgufLoader;
    let full = GgufLoader::from_file_quantized(Path::new(src)).expect("load full");
    let sh = GgufLoader::from_file_quantized(Path::new(shard)).expect("load shard");
    let fq = full.to_quantized_weights();
    let sq = sh.to_quantized_weights();
    let (elo, ehi) = tp_ring::alltoall::expert_block(n_experts, rank, world);
    let mut n_typed = 0usize;
    let mut n_f32 = 0usize;
    for name in fq.all_typed_names() {
        let e = expert_id_of(&name);
        match e {
            Some(exp) if !(exp >= elo && exp < ehi) => continue, // foreign
            _ => {}
        }
        let (fdt, fb) = fq.get_typed(&name).expect("full typed");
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
        let e = expert_id_of(&name);
        match e {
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
    // foreign experts must be ABSENT
    let mut n_absent = 0usize;
    for name in sq.all_typed_names() {
        if let Some(exp) = expert_id_of(&name) {
            assert!(
                exp >= elo && exp < ehi,
                "shard contains FOREIGN expert tensor {name}"
            );
            n_absent += 1;
        }
    }
    println!(
        "EXPORT-VERIFY rank {rank}: {n_typed} typed + {n_f32} f32 tensors bit-exact vs full; \
         shard holds {n_absent} expert tensors, all in block [{elo}, {ehi})"
    );
}
