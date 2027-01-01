//! TP round 23 gate + bench: the llama-class sharded forward over the
//! real NIXL/UCX ring, two (or N) processes.
//!
//! Modes (all take `--model <path>` unless noted):
//!   coord  --world N --port P              run the bootstrap coordinator
//!                                         (no --model needed)
//!   ref    [--world N]                     order-faithful reference in
//!                                         this process (per-rank shards +
//!                                         ring_reference combine); prints
//!                                         the logits fingerprint
//!   rank   --rank R --world N --coord H:P  distributed sharded forward
//!                                         over NixlWire; prints the
//!                                         fingerprint + timings
//!   mono                                    plain TP=1 f32 forward (the
//!                                         tolerance-class comparison +
//!                                         the perf baseline)
//!
//! Common: `--tokens K` (prompt length, deterministic pseudo-tokens),
//! `--decode K` (decode steps after prefill), `--bench K` (repeat the
//! prefill K times, fresh session each, report median), `--tf K`
//! (teacher-forced anchor leg: prefill `--tokens` ids of the fixed
//! REAL-TEXT passage (TF_TEXT, tokenized by the model's own GGUF
//! tokenizer) then K teacher-forced m=1 steps, printing per-step
//! -log p(next)/argmax/top-2 — the #51 cross-engine bar; free-running
//! greedy text identity is NOT comparable across f32 association
//! classes, ppl + agreement are — the "edge of chaos" ruling,
//! 2026-10-29).
//!
//! Gate: the script (scripts/tp-wire/) runs `ref` + N `rank` processes and
//! asserts the fingerprints are EQUAL (bit-exact vs the order-faithful
//! reference); `mono` is compared with a tolerance and timed.
//!
//! Env (GB10 recipe): NIXL_PREFIX / LD_LIBRARY_PATH / NIXL_PLUGIN_DIR,
//! UCX_NET_DEVICES pinned to the fabric interface, UCX_TLS unset.

use std::path::Path;
use std::time::Instant;

use tempura_engine::config::ModelConfig;
use tempura_engine::gguf_loader::GgufLoader;
use tempura_engine::session::InferenceSession;
use tempura_engine::tp::{
    forward_tp, forward_tp_greedy, forward_tp_reference, local_config, validate_llama_class_tp,
    ShardedQuantWeights, ShardedWeights, TpShard, TpWeights,
};
use tempura_engine::trace::TraceLevel;
use tempura_kernels::allreduce::RingAllReduce;
use tempura_kernels::AllReduce;

fn fnv1a_f32_bits(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn pseudo_tokens(n: usize, vocab: u32) -> Vec<u32> {
    // Deterministic, tokenizer-independent (the gate is TP=2 vs TP=1 on
    // the SAME tokens; realism of the text does not matter).
    (0..n)
        .map(|i| {
            let mut s = (i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0x5EED_2026;
            s ^= s >> 30;
            s = s.wrapping_mul(0xBF58476D1CE4E5B9);
            (s as u32) % vocab.max(1)
        })
        .collect()
}

struct Args {
    mode: String,
    model: String,
    world: u32,
    rank: u32,
    coord: String,
    port: u16,
    tokens: usize,
    decode: usize,
    bench: usize,
    seg_elems: usize,
    slots: usize,
    /// Round 25: run the QUANTIZED sharded path (ggml-typed blobs stay
    /// quantized per rank) instead of the f32-dequant path.
    quant: bool,
    /// #51: teacher-forced anchor steps (0 = off).
    tf: usize,
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        mode: argv.first().cloned().unwrap_or_else(|| "usage".into()),
        model: String::new(),
        world: 2,
        rank: 0,
        coord: String::new(),
        port: 29531,
        tokens: 128,
        decode: 0,
        bench: 3,
        // Round-24 sweep: 256 KiB segments are the cross-node optimum at
        // prefill shapes (512 KiB collectives: ~1.07 GB/s vs 0.75 at 16 KiB
        // segs over verbs UCX); loopback is insensitive. Bit-exactness is
        // seg-size-invariant (unit-gated across seg {1,3,1000}).
        seg_elems: 65536,
        slots: 16,
        quant: false,
        tf: 0,
    };
    let mut i = 1;
    while i < argv.len() {
        let arg = &argv[i];
        let mut take = |i: &mut usize| -> String {
            *i += 1;
            argv[*i].clone()
        };
        match arg.as_str() {
            "--model" => a.model = take(&mut i),
            "--world" | "-n" => a.world = take(&mut i).parse().unwrap(),
            "--rank" | "-r" => a.rank = take(&mut i).parse().unwrap(),
            "--coord" => a.coord = take(&mut i),
            "--port" => a.port = take(&mut i).parse().unwrap(),
            "--tokens" => a.tokens = take(&mut i).parse().unwrap(),
            "--decode" => a.decode = take(&mut i).parse().unwrap(),
            "--bench" => a.bench = take(&mut i).parse().unwrap(),
            "--seg-elems" => a.seg_elems = take(&mut i).parse().unwrap(),
            "--slots" => a.slots = take(&mut i).parse().unwrap(),
            "--quant" => a.quant = true,
            "--tf" => a.tf = take(&mut i).parse().unwrap(),
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    a
}

fn report(tag: &str, logits: &[f32], t: std::time::Duration, extra: &str) {
    let argmax = logits
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .unwrap()
        .0 as u32;
    println!(
        "TP-GATE {tag} fp={:016x} argmax={argmax} t={:.3}s {extra}",
        fnv1a_f32_bits(logits),
        t.as_secs_f32()
    );
}

/// Peak resident set size (KiB) from /proc/self/status — the round-25
/// per-rank memory-split evidence.
fn vm_hwm_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse()
                .unwrap_or(0);
        }
    }
    0
}

/// QuantizedWeights consumes its loader (mmap ownership); open a fresh
/// one per arm.
fn quant_weights(model: &str) -> tempura_engine::weights::QuantizedWeights {
    // from_file_quantized: the mmap-typed loader (from_file DEQUANTIZES to
    // f32 — the quant arm would silently run f32 shards).
    let g = GgufLoader::from_file_quantized(Path::new(model)).expect("load gguf (quant)");
    g.to_quantized_weights()
}

fn report_mem(tag: &str) {
    println!(
        "TP-GATE VmHWM {tag} {} KiB ({:.2} GiB)",
        vm_hwm_kib(),
        vm_hwm_kib() as f64 / (1 << 20) as f64
    );
}

/// The teacher-forced anchor's fixed REAL-TEXT passage (wikitext-style
/// prose). WHY real text and not pseudo-tokens (#51): the anchor's
/// near-tie decomposition needs CONFIDENT positions — random tokens are
/// OOD for a trained model, the logits flatten, every position becomes
/// a "near-tie" and the decomposition proves nothing. Real prose gives
/// sharp top-2 gaps almost everywhere; the association class then
/// flips only the rare genuine near-ties, which is exactly the
/// org-law's ppl/agreement bar (the "edge of chaos" ruling applied to
/// the server shape).
const TF_TEXT: &str = r#"The city of Paris is the capital and largest city of France, with an estimated population of two million residents. Located in the north of the country on the river Seine, Paris has been a major settlement for more than two thousand years, and by the twelfth century it had become one of the largest cities in Europe. The city is home to some of the finest museums in the world, including the Louvre, which houses the Mona Lisa, and the Musée d'Orsay, known for its collection of impressionist paintings. Visitors from every country travel to see the Eiffel Tower, the Gothic cathedral of Notre Dame, and the Arc de Triomphe at the western end of the Champs Élysées.

France itself is a unitary semi-presidential republic, and its government has been based in Paris since the Middle Ages. The French National Assembly and the Senate both meet in the city, and the President resides at the Élysée Palace. The country is divided into eighteen administrative regions, thirteen of which are in metropolitan France and five of which are overseas. Each region is further divided into departments, of which there are one hundred and one in total. The economy of France is among the largest in the world, driven by tourism, manufacturing, and financial services. Millions of visitors arrive every year, making tourism one of the most important industries in the country.

The history of the region is long and complex. Celtic tribes settled the area in the Iron Age, and the Romans later founded the city of Lutetia on the left bank of the Seine. After the fall of the Roman Empire, the Frankish kingdoms rose to power, and Clovis I made Paris his capital in the sixth century. The city grew in importance during the medieval period, becoming a center of learning and religion. The University of Paris, founded in the twelfth century, was one of the first universities in Europe and attracted scholars from across the continent. Today the city remains a global center for art, fashion, science, and culture, and it continues to be one of the most visited cities in the world."#;

/// The teacher-forced anchor leg (#51): score the FIXED real-text token
/// sequence under this arm's forward — per-step -log p(next), argmax,
/// top-2 logits (first-max ordering, matching `greedy_argmax`). The
/// mono and sharded arms print IDENTICALLY-shaped lines, so the driver
/// script compares them at the ppl/agreement level: cross-engine
/// free-running greedy TEXT identity is not a valid bar for engines
/// that differ in f32 association by design (one argmax flip
/// free-runs into a different continuation — the "edge of chaos"
/// ruling, org AGENTS practice 4); teacher-forced nll + per-position
/// agreement are. The f64 logsumexp post-processing is identical on
/// every arm, so the comparison isolates the forward's own bits.
fn tf_leg(
    tag: &str,
    config: &ModelConfig,
    tokens: &[u32],
    prefill: usize,
    steps: usize,
    mut fwd: impl FnMut(&mut InferenceSession, &[u32]) -> Vec<f32>,
) {
    assert!(steps > 0, "tf leg needs >= 1 step");
    assert!(
        prefill + steps <= tokens.len(),
        "tf leg needs prefill {prefill} + steps {steps} <= {} tokens",
        tokens.len()
    );
    let mut session = InferenceSession::new(config, TraceLevel::Off, 4);
    let mut nll = 0f64;
    let mut logits = fwd(&mut session, &tokens[..prefill]);
    for i in 0..steps {
        let next = tokens[prefill + i];
        assert!(
            (next as usize) < logits.len(),
            "tf token {next} outside logits"
        );
        let mut m = f64::NEG_INFINITY;
        for &l in &logits {
            m = m.max(l as f64);
        }
        let mut z = 0f64;
        for &l in &logits {
            z += (l as f64 - m).exp();
        }
        let neg_lp = m + z.ln() - logits[next as usize] as f64;
        nll += neg_lp;
        let mut l0 = f32::NEG_INFINITY;
        let mut a0 = 0u32;
        for (j, &v) in logits.iter().enumerate() {
            if v > l0 {
                l0 = v;
                a0 = j as u32;
            }
        }
        let mut l1 = f32::NEG_INFINITY;
        for (j, &v) in logits.iter().enumerate() {
            if j != a0 as usize && v > l1 {
                l1 = v;
            }
        }
        println!(
            "TP-GATE TFSTEP {tag} {i} {next} {a0} {:08x} {:08x} {neg_lp:.9}",
            l0.to_bits(),
            l1.to_bits()
        );
        if i + 1 < steps {
            logits = fwd(&mut session, &[next]);
        }
    }
    let mean = nll / steps as f64;
    println!(
        "TP-GATE TF {tag} steps={steps} nll={nll:.9} mean_nll={mean:.9} ppl={:.6}",
        mean.exp()
    );
}

fn main() {
    let a = parse_args();
    match a.mode.as_str() {
        "coord" => {
            tp_ring::bootstrap::coordinator(a.world as usize, a.port).unwrap();
            return;
        }
        "ref" | "rank" | "mono" => {}
        other => {
            eprintln!("usage: tp_gate <coord|ref|rank|mono> [--model M] [--world N] ...");
            panic!("unknown mode {other}");
        }
    }

    // --quant loads via the mmap-typed loader: config + quantized tensor
    // views, NO f32 dequant (a 32B model's f32 dequant is ~131 GB — the
    // round-27 OOM on the GB10s). The f32 `gguf` only exists for the
    // non-quant arms.
    let gguf = if a.quant {
        None
    } else {
        Some(GgufLoader::from_file(Path::new(&a.model)).expect("load gguf"))
    };
    let mut config: ModelConfig = match &gguf {
        Some(g) => g.config.clone(),
        None => GgufLoader::from_file_quantized(Path::new(&a.model))
            .expect("load gguf (quant)")
            .config
            .clone(),
    };
    // TP v1 runs the f32 contiguous KV path; the f16 KV pool's append is
    // x86-only today. Clear the GGUF's flag so ALL arms (ref/rank/mono)
    // share the same storage class — the gate compares arms, and the
    // dtype is pinned identically on every side.
    if config.use_f16_kv {
        println!("note: clearing use_f16_kv (TP v1 = f32 KV on all arms)");
        config.use_f16_kv = false;
    }
    let dims = validate_llama_class_tp(&config, a.world).expect("validate llama-class TP");
    println!(
        "model: layers={} h={} heads={}/{} inter={} vocab={} | tp world {} (heads_loc={} kv_loc={} inter_loc={} | pads q={} kv={} inter={}, round-28 head padding)",
        config.num_layers,
        config.hidden_size,
        config.num_attention_heads,
        config.num_kv_heads,
        config.intermediate_size,
        config.vocab_size,
        a.world,
        dims.heads_loc,
        dims.kv_heads_loc,
        dims.inter_loc,
        dims.q_pad,
        dims.kv_pad,
        dims.inter_pad
    );
    let tokens = pseudo_tokens(a.tokens, config.vocab_size as u32);
    // The anchor's REAL-TEXT tokens: tokenize the fixed passage with the
    // model's OWN GGUF tokenizer so mono and rank arms score byte-identical
    // ids (a metadata-only mmap — cheap even for the quant arm).
    let tf_tokens = if a.tf > 0 {
        let g =
            GgufLoader::from_file_quantized(Path::new(&a.model)).expect("load gguf (tf tokenizer)");
        let tok = tempura_engine::tokenizer::Tokenizer::from_gguf_metadata(&g.metadata)
            .expect("tokenizer from gguf metadata");
        let ids = tok.encode(TF_TEXT).expect("encode the anchor passage");
        assert!(
            ids.len() >= a.tokens + a.tf,
            "the anchor passage tokenizes to {} ids, needs prefill {} + steps {}",
            ids.len(),
            a.tokens,
            a.tf
        );
        ids
    } else {
        Vec::new()
    };

    match a.mode.as_str() {
        "ref" => {
            let shards: Vec<Box<dyn TpWeights>> = if a.quant {
                let qw = quant_weights(&a.model);
                (0..a.world)
                    .map(|r| {
                        Box::new(
                            ShardedQuantWeights::load(&qw, &config, TpShard::new(r, a.world))
                                .unwrap(),
                        ) as Box<dyn TpWeights>
                    })
                    .collect()
            } else {
                (0..a.world)
                    .map(|r| {
                        Box::new(
                            ShardedWeights::load(
                                gguf.as_ref().unwrap(),
                                &config,
                                TpShard::new(r, a.world),
                            )
                            .unwrap(),
                        ) as Box<dyn TpWeights>
                    })
                    .collect()
            };
            let lcfg = local_config(&config, &dims, a.world);
            let mut sessions: Vec<InferenceSession> = (0..a.world)
                .map(|_| InferenceSession::new(&lcfg, TraceLevel::Off, 1))
                .collect();
            let t0 = Instant::now();
            let logits = forward_tp_reference(&config, &shards, &mut sessions, &tokens).unwrap();
            report("REF", &logits, t0.elapsed(), &format!("world={}", a.world));
            report_mem("ref");
        }
        "rank" => {
            let shard: Box<dyn TpWeights> = if a.quant {
                let qw = quant_weights(&a.model);
                Box::new(
                    ShardedQuantWeights::load(&qw, &config, TpShard::new(a.rank, a.world)).unwrap(),
                )
            } else {
                Box::new(
                    ShardedWeights::load(
                        gguf.as_ref().unwrap(),
                        &config,
                        TpShard::new(a.rank, a.world),
                    )
                    .unwrap(),
                )
            };
            let lcfg = local_config(&config, &dims, a.world);
            let mut session = InferenceSession::new(&lcfg, TraceLevel::Off, 2);

            // The wire is sized at the MAX collective: round 25's
            // vocab-parallel gathers need world * max(seq*hidden
            // [embedding gather], vocab [lm_head gather]); the layer
            // allreduces (seq*hidden) and the argmax collective
            // (2*world) sit below it. The lm_head gather is the PADDED
            // vocab (round 27): world * ceil(vocab/world).
            let vocab_padded =
                a.world as usize * (config.vocab_size + a.world as usize - 1) / a.world as usize;
            let max_elems =
                a.world as usize * (a.tokens.max(1) * config.hidden_size).max(vocab_padded);
            let cfg = tp_ring::schedule::RingConfig {
                rank: a.rank,
                world: a.world,
                elems: max_elems,
                seg_elems: a.seg_elems,
                slots: a.slots,
            };
            let coord = if a.coord.is_empty() {
                format!("127.0.0.1:{}", a.port)
            } else {
                a.coord.clone()
            };
            let t_wire = Instant::now();
            let wire = tp_ring::nixl::NixlWire::bind(&cfg, &coord).expect("bind ring wire");
            let ar = RingAllReduce::new(wire, cfg);
            println!("wire bound in {:.2}s", t_wire.elapsed().as_secs_f32());

            // gate leg: one prefill (+ optional decode steps)
            let t0 = Instant::now();
            let logits = forward_tp(&config, &shard, &mut session, &ar, &tokens).unwrap();
            report(
                "RANK",
                &logits,
                t0.elapsed(),
                &format!("rank={} world={}", a.rank, a.world),
            );
            report_mem(&format!("rank{}", a.rank));
            println!(
                "TP-GATE WEIGHTS rank{} {} bytes ({:.2} GiB)",
                a.rank,
                shard.weight_bytes(),
                shard.weight_bytes() as f64 / (1 << 30) as f64
            );
            let sd = shard.dims();
            println!(
                "TP-GATE WINDOW rank{} heads {}/{} kv {}/{} inter {}/{} (real/padded)",
                a.rank,
                sd.heads_real_loc,
                sd.heads_loc,
                sd.kv_heads_real_loc,
                sd.kv_heads_loc,
                sd.inter_real_loc,
                sd.inter_loc
            );
            // First-max argmax (the greedy collective's reference rule).
            let first_max = |l: &[f32]| -> u32 {
                let mut best = f32::NEG_INFINITY;
                let mut idx = 0u32;
                for (i, &v) in l.iter().enumerate() {
                    if v > best {
                        best = v;
                        idx = i as u32;
                    }
                }
                idx
            };
            // Gate the argmax collective end-to-end: greedy over the SAME
            // prompt on a throwaway session must equal the logits path's
            // first-max (the unit test pins the multi-step chain).
            if a.decode > 0 {
                let mut s_gate = InferenceSession::new(&lcfg, TraceLevel::Off, 2);
                let g = forward_tp_greedy(&config, &shard, &mut s_gate, &ar, &tokens).unwrap();
                assert_eq!(
                    g,
                    first_max(&logits),
                    "greedy collective must equal the logits path's first-max"
                );
                println!("TP-GATE GREEDY ok=1 (argmax collective == first-max)");
            }
            let mut last = first_max(&logits);
            for _ in 0..a.decode {
                let t1 = Instant::now();
                last = forward_tp_greedy(&config, &shard, &mut session, &ar, &[last]).unwrap();
                println!("TP-GATE DECODE t={:.4}s", t1.elapsed().as_secs_f32());
            }

            // bench leg: repeated prefills, fresh session each
            if a.bench > 0 {
                let mut times = Vec::with_capacity(a.bench);
                for _ in 0..a.bench {
                    let mut s = InferenceSession::new(&lcfg, TraceLevel::Off, 2);
                    let t = Instant::now();
                    forward_tp(&config, &shard, &mut s, &ar, &tokens).unwrap();
                    times.push(t.elapsed().as_secs_f32());
                }
                times.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let med = times[times.len() / 2];
                println!(
                    "TP-GATE BENCH rank={} prefill {} tokens: median {:.3}s = {:.1} tok/s ({} runs: {:?})",
                    a.rank,
                    a.tokens,
                    med,
                    a.tokens as f32 / med,
                    times.len(),
                    times
                );
            }
            // #51: the teacher-forced anchor leg (mono-vs-rank comparison
            // driven by the server gate; rank-vs-rank bit-identity gated
            // by the driver). The session is built from the LOCAL config
            // (every rank-mode leg's discipline — the cache carries the
            // sharded kv geometry); the forward keeps the GLOBAL config.
            if a.tf > 0 {
                let cfg = &config;
                let w: &dyn TpWeights = shard.as_ref();
                let ar: &dyn AllReduce = &ar;
                tf_leg("rank", &lcfg, &tf_tokens, a.tokens, a.tf, |s, toks| {
                    forward_tp(cfg, w, s, ar, toks).unwrap()
                });
            }
            // Flush the sender worker so the peer's final notifications
            // are delivered (the round-22 lesson).
            ar.flush_grace(2000);
            tp_ring::prof::dump(&format!("rank{}", a.rank));
        }
        "mono" => {
            let mut model = tempura_engine::model::TransformerModel::new(
                config.clone(),
                tempura_engine::pipeline::KernelPipeline::cpu_verified(),
            );
            if a.quant {
                // the real mono serving path for quantized GGUFs
                let qw = quant_weights(&a.model);
                let mono_bytes: usize = qw
                    .all_typed_names()
                    .iter()
                    .filter_map(|n| qw.get_typed(n).map(|(_, d)| d.len()))
                    .sum::<usize>()
                    + qw.f32_tensor_names()
                        .iter()
                        .filter_map(|n| qw.get_f32(n).map(|d| d.len() * 4))
                        .sum::<usize>();
                println!(
                    "TP-GATE WEIGHTS mono-typed {} bytes ({:.2} GiB)",
                    mono_bytes,
                    mono_bytes as f64 / (1 << 30) as f64
                );
                let mut session = InferenceSession::new(&config, TraceLevel::Off, 3);
                let t0 = Instant::now();
                let logits = model.forward_quantized(&mut session, &tokens, &qw);
                report("MONO", &logits, t0.elapsed(), "world=1 quantized");
                report_mem("mono-quant");
                // Round 28: the quantized mono arm honors --decode/--bench
                // too (the 32B's f32-dequant mono OOMs — the scaling curve
                // needs mono decode on the quant path).
                let mut last = logits
                    .iter()
                    .enumerate()
                    .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                    .unwrap()
                    .0 as u32;
                for _ in 0..a.decode {
                    let t1 = Instant::now();
                    let logits = model.forward_quantized(&mut session, &[last], &qw);
                    last = logits
                        .iter()
                        .enumerate()
                        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                        .unwrap()
                        .0 as u32;
                    println!("TP-GATE DECODE-MONO t={:.4}s", t1.elapsed().as_secs_f32());
                }
                if a.bench > 0 {
                    let mut times = Vec::with_capacity(a.bench);
                    for _ in 0..a.bench {
                        let mut s = InferenceSession::new(&config, TraceLevel::Off, 3);
                        let t = Instant::now();
                        model.forward_quantized(&mut s, &tokens, &qw);
                        times.push(t.elapsed().as_secs_f32());
                    }
                    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
                    let med = times[times.len() / 2];
                    println!(
                        "TP-GATE BENCH mono prefill {} tokens: median {:.3}s = {:.1} tok/s ({} runs: {:?})",
                        a.tokens,
                        med,
                        a.tokens as f32 / med,
                        times.len(),
                        times
                    );
                }
                // #51: the teacher-forced anchor leg (the mono side of the
                // server gate's cross-engine comparison).
                if a.tf > 0 {
                    let cfg = &config;
                    let qw = &qw;
                    tf_leg("mono", cfg, &tf_tokens, a.tokens, a.tf, |s, toks| {
                        model.forward_quantized(s, toks, qw)
                    });
                }
                return;
            }
            model
                .load_weights(gguf.as_ref().unwrap())
                .expect("load full weights");
            let mut session = InferenceSession::new(&config, TraceLevel::Off, 3);
            let t0 = Instant::now();
            let logits = model.forward(&mut session, &tokens);
            report("MONO", &logits, t0.elapsed(), "world=1");
            report_mem("mono");
            let mut last = logits
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                .unwrap()
                .0 as u32;
            for _ in 0..a.decode {
                let t1 = Instant::now();
                let logits = model.forward(&mut session, &[last]);
                last = logits
                    .iter()
                    .enumerate()
                    .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                    .unwrap()
                    .0 as u32;
                println!("TP-GATE DECODE-MONO t={:.4}s", t1.elapsed().as_secs_f32());
            }
            if a.bench > 0 {
                let mut times = Vec::with_capacity(a.bench);
                for _ in 0..a.bench {
                    let mut s = InferenceSession::new(&config, TraceLevel::Off, 3);
                    let t = Instant::now();
                    model.forward(&mut s, &tokens);
                    times.push(t.elapsed().as_secs_f32());
                }
                times.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let med = times[times.len() / 2];
                println!(
                    "TP-GATE BENCH mono prefill {} tokens: median {:.3}s = {:.1} tok/s ({} runs: {:?})",
                    a.tokens,
                    med,
                    a.tokens as f32 / med,
                    times.len(),
                    times
                );
            }
            // #51: the teacher-forced anchor leg (the mono side of the
            // server gate's cross-engine comparison).
            if a.tf > 0 {
                tf_leg("mono", &config, &tf_tokens, a.tokens, a.tf, |s, toks| {
                    model.forward(s, toks)
                });
            }
        }
        _ => unreachable!(),
    }
}
