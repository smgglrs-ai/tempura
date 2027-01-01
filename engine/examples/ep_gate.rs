//! EP round 29 gate + bench: the qwen4 EXPERT-PARALLEL CPU forward over
//! the UvWire A2A extension (real RDMA, GB10 fabric).
//!
//! Modes (all take `--model <path>` unless noted):
//!   coord  --world N --port P              the bootstrap coordinator
//!   mono   --model FULL.gguf               the monolithic CPU forward
//!                                         (the bit-exactness reference —
//!                                         EP's combine IS mono's order)
//!   rank   --rank R --world N --coord H:P  the EP forward over the rank's
//!            --model SHARD.gguf            exported expert shard
//!
//! Common: `--tokens K` (deterministic pseudo-token prompt), `--decode K`
//! (greedy chain steps, each a 1-token forward), `--bench K` (repeat the
//! prefill K times, median), `--seg-bytes B --slots S` (the A2A stage).
//!
//! Gate: run `mono` once and N `rank` processes; compare the printed
//! logits fingerprints (must be EQUAL — bit-exact vs mono by
//! construction) and the greedy chains.
//!
//! NO DeepSeek models in any mode — the round's standing ban.

use std::path::Path;
use std::time::Instant;

use tempura_engine::config::ModelConfig;
use tempura_engine::ep::{EpExchange, EpRun};
use tempura_engine::gguf_loader::GgufLoader;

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
    (0..n)
        .map(|i| {
            let mut s = (i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0x5EED_2029;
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
    seg_bytes: usize,
    slots: usize,
    max_seq: usize,
    /// ROUND 30: the COMPOSED TP+EP rank (attention windows + vocab/PLE
    /// row shards + the expert block; the fingerpring gate runs
    /// forward_qwen4_ep_tp).
    tp: bool,
    /// ROUND 33: GPU phase round 2 — the per-rank shards load onto the
    /// device (CutileGpuModel::from_quantized) and every projection GEMM
    /// bridges through the GPU (mono: forward_qwen4_on_gpu, the
    /// stage-1/res ladder with the reference bisect envs; rank:
    /// forward_qwen4_ep_tp_on_gpu). Requires the cutile feature.
    gpu: bool,
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        mode: argv.first().cloned().unwrap_or_else(|| "usage".into()),
        model: String::new(),
        world: 3,
        rank: 0,
        coord: String::new(),
        port: 29533,
        tokens: 64,
        decode: 8,
        bench: 0,
        seg_bytes: 256 * 1024,
        slots: 16,
        max_seq: 4096,
        tp: false,
        gpu: false,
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
            "--seg-bytes" => a.seg_bytes = take(&mut i).parse().unwrap(),
            "--slots" => a.slots = take(&mut i).parse().unwrap(),
            "--max-seq" => a.max_seq = take(&mut i).parse().unwrap(),
            "--tp" => a.tp = true,
            "--gpu" => a.gpu = true,
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    a
}

fn report(tag: &str, logits: &[f32], t: std::time::Duration, extra: &str) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut idx = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            idx = i as u32;
        }
    }
    println!(
        "EP-GATE {tag} fp={:016x} argmax={idx} t={:.3}s {extra}",
        fnv1a_f32_bits(logits),
        t.as_secs_f32(),
    );
    idx
}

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

fn load_config(
    model: &str,
    max_seq: usize,
) -> (ModelConfig, tempura_engine::weights::QuantizedWeights) {
    // split-GGUF (`-NNNNN-of-MMMMM`) inputs: the canonical Qwen4-35B-A3B
    // form — from_path_quantized reads all shards (RAM-merged). The EP
    // rank arm gets a SINGLE exported shard file (not split-named).
    let p = Path::new(model);
    let is_split = p
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.ends_with(".gguf") && n.contains("-of-"))
        .unwrap_or(false);
    let gguf = if is_split {
        GgufLoader::from_path_quantized(p).unwrap_or_else(|e| panic!("load split {model}: {e}"))
    } else {
        GgufLoader::from_file_quantized(p).unwrap_or_else(|e| panic!("load {model}: {e}"))
    };
    let mut config = gguf.config.clone();
    if config.use_f16_kv {
        println!("note: clearing use_f16_kv (EP v1 = f32 KV, all arms pinned)");
        config.use_f16_kv = false;
    }
    config.max_seq_len = config.max_seq_len.min(max_seq);
    let qw = gguf.to_quantized_weights();
    (config, qw)
}

fn validate_ep(config: &ModelConfig, world: u32) {
    assert!(
        config.qwen4.is_some(),
        "EP v1 is the qwen4exp CPU forward (config family mismatch)"
    );
    assert!(
        config.n_experts >= world as usize,
        "EP v1: n_experts {} < world {world} leaves empty blocks",
        config.n_experts
    );
    assert!(config.n_experts_used >= 1);
}

fn main() {
    let a = parse_args();
    match a.mode.as_str() {
        "coord" => {
            tp_ring::bootstrap::coordinator(a.world as usize, a.port).unwrap();
            return;
        }
        "selftest" => {
            // collective-only multi-process gate: the SYNTHETIC EP
            // exchange (deterministic routing + contributions hashed from
            // the RECEIVED dispatch rows) over the real A2A wire, each
            // rank comparing the distributed result against the locally
            // computed order-faithful reference (tp_ring::alltoall::
            // ep_reference — mono semantics). No model, no forward.
            // --bench K repeats the whole exchange K times at m=1 (the
            // DECODE cadence — round/meta continuity across many steps).
            let iters = a.bench.max(1);
            let m = a.tokens.max(1);
            let n_experts = 64usize.max(a.world as usize * 9);
            let k = 3usize;
            let h = 32usize;
            let coord = if a.coord.is_empty() {
                format!("127.0.0.1:{}", a.port)
            } else {
                a.coord.clone()
            };
            let a2a = tp_ring::alltoall::A2aConfig {
                rank: a.rank,
                world: a.world,
                max_rows: m,
                row_elems: h,
                seg_bytes: a.seg_bytes,
                slots: a.slots,
            };
            let ring = tp_ring::schedule::RingConfig {
                rank: a.rank,
                world: a.world,
                elems: h.max(a.world as usize),
                seg_elems: 1024,
                slots: 4,
            };
            let wire = tp_ring::uvwire::UvWire::bind_a2a(&ring, &a2a, &coord)
                .unwrap_or_else(|e| panic!("bind: {e}"));
            let mut ep = EpRun::new(wire, a.rank, a.world, n_experts, h, m, a.seg_bytes, a.slots);
            use tempura_engine::ep::EpExchange;
            // deterministic routing: token t selects (t*7 + i*5) % E
            let selected: Vec<Vec<usize>> = (0..m)
                .map(|t| (0..k).map(|i| (t * 7 + i * 5) % n_experts).collect())
                .collect();
            // rows: home rank's bytes
            let mut input = vec![0f32; m * h];
            for t in 0..m {
                for j in 0..h {
                    input[t * h + j] =
                        tp_ring::schedule::prng_f32(0xC0FFEE + a.world as u64, t as u32, j);
                }
            }
            // reference: contributions in (rank, expert asc) order — the
            // hash reads the HOME row bytes; every rank computes the same
            // expectation monolithically.
            let contrib = |t: usize, e: usize| -> Vec<f32> {
                (0..h)
                    .map(|j| {
                        // NOTE: contributions may hash the row (t) AND the
                        // expert — any deterministic function works; the
                        // ORDER is what is gated.
                        let salt = tp_ring::schedule::prng_f32(e as u64 * 77 + 3, t as u32, j);
                        let base =
                            tp_ring::schedule::prng_f32(0xC0FFEE + a.world as u64, t as u32, j);
                        base * 0.001 + salt - 0.5
                    })
                    .collect()
            };
            let mut items: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); a.world as usize];
            for r in 0..a.world as usize {
                let (lo, hi) = tp_ring::alltoall::expert_block(n_experts, r as u32, a.world);
                for e in lo..hi {
                    for t in 0..m {
                        if selected[t].contains(&e) {
                            items[r].push((t, contrib(t, e)));
                        }
                    }
                }
            }
            let expected = tp_ring::alltoall::ep_reference(m, h, &items);

            // distributed run (repeated: the decode cadence)
            for it in 0..iters {
                let m_i = if iters == 1 { m } else { 1usize };
                let tok0 = it % 11; // vary the home/expert spread per iter
                let selected: Vec<Vec<usize>> = (0..m_i)
                    .map(|t| {
                        let t = t + tok0;
                        (0..k).map(|i| (t * 7 + i * 5) % n_experts).collect()
                    })
                    .collect();
                let input_i: Vec<f32> = (tok0..tok0 + m_i)
                    .flat_map(|t| {
                        (0..h).map(move |j| {
                            tp_ring::schedule::prng_f32(0xC0FFEE + a.world as u64, t as u32, j)
                        })
                    })
                    .collect();
                let mut rows = vec![0f32; m_i * h];
                ep.dispatch(&input_i, m_i, n_experts, &selected, &mut rows)
                    .unwrap();
                // dispatch integrity: received rows are the home's bytes
                for t in 0..m_i {
                    let expect: Vec<f32> = (0..h)
                        .map(|j| {
                            tp_ring::schedule::prng_f32(
                                0xC0FFEE + a.world as u64,
                                (t + tok0) as u32,
                                j,
                            )
                        })
                        .collect();
                    assert_eq!(
                        &rows[t * h..(t + 1) * h],
                        &expect[..],
                        "selftest dispatch must deliver the home row bytes (iter {it})"
                    );
                }
                // items for THIS iteration's selection
                let mut mine: Vec<(usize, Vec<f32>)> = Vec::new();
                {
                    let (lo, hi) = ep.block();
                    for e in lo..hi {
                        for t in 0..m_i {
                            if selected[t].contains(&e) {
                                mine.push((t, contrib(t + tok0, e)));
                            }
                        }
                    }
                }
                let mut expected_i: Vec<Vec<f32>> = vec![vec![0f32; h]; m_i];
                {
                    // fold all ranks' items in (rank, e) order
                    let mut contributions: Vec<Vec<(usize, Vec<f32>)>> =
                        vec![Vec::new(); a.world as usize];
                    for r in 0..a.world as usize {
                        let (lo, hi) =
                            tp_ring::alltoall::expert_block(n_experts, r as u32, a.world);
                        for e in lo..hi {
                            for t in 0..m_i {
                                if selected[t].contains(&e) {
                                    contributions[r].push((t, contrib(t + tok0, e)));
                                }
                            }
                        }
                    }
                    for rank_items in &contributions {
                        for (t, row) in rank_items {
                            for j in 0..h {
                                expected_i[*t][j] += row[j];
                            }
                        }
                    }
                }
                let mut out = vec![0f32; m_i * h];
                ep.combine(m_i, &mine, &mut out).unwrap();
                for t in 0..m_i {
                    assert_eq!(
                        &out[t * h..(t + 1) * h],
                        &expected_i[t][..],
                        "selftest combine mismatch (iter {it}, rank {}, token {})",
                        a.rank,
                        t
                    );
                }
                let _ = items;
            }
            let (posted, recv) = ep.wire_bytes();
            println!(
                "EP-SELFTEST rank {} PASS (m={m} iters={iters} h={h} E={n_experts} k={k}) wire posted={posted} recv={recv} items={}",
                a.rank,
                ep.rank_items()
            );
            use tp_ring::alltoall::A2aWire as _;
            ep.wire.flush_grace(2000).ok();
            return;
        }
        "mono" | "rank" => {}
        other => {
            eprintln!("usage: ep_gate <coord|selftest|mono|rank> [--model M] ...");
            panic!("unknown mode {other}");
        }
    }

    let (config, mut qw) = load_config(&a.model, a.max_seq);
    validate_ep(&config, a.world);
    let h = config.hidden_size;
    let q4 = config.qwen4.clone().unwrap();
    let n_experts = config.n_experts;
    let tokens = pseudo_tokens(a.tokens, config.vocab_size as u32);
    let (blo, bhi) = tp_ring::alltoall::expert_block(n_experts, a.rank, a.world);
    println!(
        "model: layers={} h={} vocab={} experts={} k={} | EP world {} rank {} block [{blo},{bhi})",
        config.num_layers, h, config.vocab_size, n_experts, config.n_experts_used, a.world, a.rank
    );

    match a.mode.as_str() {
        "mono" => {
            // ROUND 33: the GPU mono arm — the reference ladder's stage-1
            // class (the gate's bisect envs pin the arms; see
            // forward_qwen4_ep_tp_on_gpu's doc for the class contract).
            #[cfg(feature = "cutile")]
            let gpu_model = if a.gpu {
                Some(
                    tempura_engine::cutile_gpu_forward::CutileGpuModel::from_quantized(
                        &mut qw, &config,
                    )
                    .unwrap_or_else(|e| panic!("mono GPU model: {e}")),
                )
            } else {
                None
            };
            #[cfg(feature = "cutile")]
            let fwd = |session: &mut tempura_engine::session::InferenceSession,
                       toks: &[u32]|
             -> Vec<f32> {
                match &gpu_model {
                    Some(g) => tempura_engine::qwen4::forward_qwen4_on_gpu(
                        g, &qw, &config, &q4, session, toks,
                    ),
                    None => tempura_engine::qwen4::forward_qwen4(&qw, &config, &q4, session, toks),
                }
            };
            #[cfg(not(feature = "cutile"))]
            let fwd = |session: &mut tempura_engine::session::InferenceSession,
                       toks: &[u32]|
             -> Vec<f32> {
                assert!(!a.gpu, "--gpu requires the cutile feature");
                tempura_engine::qwen4::forward_qwen4(&qw, &config, &q4, session, toks)
            };
            let mut session = tempura_engine::session::InferenceSession::new(
                &config,
                tempura_engine::trace::TraceLevel::Off,
                3,
            );
            let t0 = Instant::now();
            let logits = fwd(&mut session, &tokens);
            let argmax = report("MONO", &logits, t0.elapsed(), "");
            let mut last = argmax;
            for _ in 0..a.decode {
                let t1 = Instant::now();
                let logits = fwd(&mut session, &[last]);
                let mut best = f32::NEG_INFINITY;
                for (i, &v) in logits.iter().enumerate() {
                    if v > best {
                        best = v;
                        last = i as u32;
                    }
                }
                println!(
                    "EP-GATE DECODE-MONO t={:.4}s tok={last}",
                    t1.elapsed().as_secs_f32()
                );
            }
            println!("EP-GATE VmHWM mono {} KiB", vm_hwm_kib());
            if a.bench > 0 {
                let mut times = Vec::with_capacity(a.bench);
                for _ in 0..a.bench {
                    let mut s = tempura_engine::session::InferenceSession::new(
                        &config,
                        tempura_engine::trace::TraceLevel::Off,
                        3,
                    );
                    let t = Instant::now();
                    fwd(&mut s, &tokens);
                    times.push(t.elapsed().as_secs_f32());
                }
                times.sort_by(|x, y| x.partial_cmp(y).unwrap());
                println!(
                    "EP-GATE BENCH mono prefill {} tokens: median {:.3}s ({:.1} tok/s)",
                    a.tokens,
                    times[times.len() / 2],
                    a.tokens as f32 / times[times.len() / 2]
                );
            }
        }
        "rank" => {
            // the rank's shard: foreign-expert tensors ABSENT (the export
            // tool's contract); moe_ffn_ep never queries them.
            let coord = if a.coord.is_empty() {
                format!("127.0.0.1:{}", a.port)
            } else {
                a.coord.clone()
            };
            // the a2a stage: worst-case group = frame_len(max_rows, h)
            let max_rows = a.tokens.max(1);
            let a2a = tp_ring::alltoall::A2aConfig {
                rank: a.rank,
                world: a.world,
                max_rows,
                row_elems: h,
                seg_bytes: a.seg_bytes,
                slots: a.slots,
            };
            // the ring protocol rides the same wire in v1 EP but is idle;
            // size its buffers minimal.
            let ring = tp_ring::schedule::RingConfig {
                rank: a.rank,
                world: a.world,
                elems: h.max(a.world as usize),
                seg_elems: 1024,
                slots: 4,
            };
            let t_wire = Instant::now();
            let wire = tp_ring::uvwire::UvWire::bind_a2a(&ring, &a2a, &coord)
                .unwrap_or_else(|e| panic!("bind a2a wire: {e}"));
            println!("wire bound in {:.2}s", t_wire.elapsed().as_secs_f32());
            // ROUND 33 blocker fix — THE ENGAGEMENT ASSERTION: with
            // TEMPURA_WIRE_COMPOSITE=1 the wire MUST carry live composite
            // dev ptrs. A silent CPU-only degradation (the merge battery's
            // finding: the capstone ran with dead composite buffers) is a
            // GATE FAILURE, not a fallback.
            if std::env::var("TEMPURA_WIRE_COMPOSITE").as_deref() == Ok("1") {
                let p = wire.composite_ptrs().unwrap_or_else(|| {
                    panic!(
                        "rank {}: TEMPURA_WIRE_COMPOSITE=1 but the wire carries NO composite dev ptrs — silent CPU-only degradation is a gate failure (see rank log tail)",
                        a.rank
                    )
                });
                println!(
                    "COMPOSITE_ENGAGED rank={} data={:#x} stage={:#x} a2a_stage_fwd={:#x} a2a_stage_rev={:#x} a2a_send_fwd={:#x} a2a_send_rev={:#x} ring_bytes={}",
                    a.rank, p.data, p.stage, p.a2a_stage_fwd, p.a2a_stage_rev, p.a2a_send_fwd, p.a2a_send_rev, p.ring_bytes
                );
            }
            let mut ep: EpRun<_> = EpRun::new(
                wire,
                a.rank,
                a.world,
                n_experts,
                h,
                max_rows,
                a.seg_bytes,
                a.slots,
            );
            // ROUND 30 — the composed arm: validate the qwen4 config for
            // TP+EP, stamp this rank's window, run the windowed heads on
            // the LOCAL session config.
            let (tp_dims, fwd_cfg) = if a.tp {
                let base = tempura_engine::tp::validate_qwen4_composed_tp_ep(&config, a.world)
                    .unwrap_or_else(|e| panic!("composed validation: {e}"));
                let dims = tempura_engine::tp::stamp_rank_composed(
                    base,
                    &config,
                    tempura_engine::tp::TpShard::new(a.rank, a.world),
                )
                .unwrap_or_else(|e| panic!("composed stamp: {e}"));
                let mut local = config.clone();
                local.num_attention_heads = dims.heads_loc;
                local.num_kv_heads = dims.kv_heads_loc;
                println!(
                    "composed rank {}: heads {}/{} (real {}), kv {}/{} (real {}), vocab [{}, {}) loc {}, q_pad {} kv_pad {} vocab_pad {}",
                    a.rank,
                    dims.heads_loc,
                    config.num_attention_heads,
                    dims.heads_real_loc,
                    dims.kv_heads_loc,
                    config.num_kv_heads,
                    dims.kv_heads_real_loc,
                    dims.vocab_lo,
                    dims.vocab_lo + dims.vocab_loc,
                    dims.vocab_loc,
                    dims.q_pad,
                    dims.kv_pad,
                    dims.vocab_pad,
                );
                (Some(dims), local)
            } else {
                (None, config.clone())
            };
            let mut session = tempura_engine::session::InferenceSession::new(
                &fwd_cfg,
                tempura_engine::trace::TraceLevel::Off,
                2,
            );
            // ROUND 33: the GPU rank arm — the SHARD uploads to this
            // node's GPU (the memory split in device memory) and the
            // composed forward bridges every projection GEMM. v1: --gpu
            // on ranks is the composed (--tp) arm.
            #[cfg(feature = "cutile")]
            let gpu_model = if a.gpu {
                assert!(
                    a.tp && tp_dims.is_some(),
                    "--gpu rank arm is the composed (--tp) arm in v1"
                );
                Some(
                    tempura_engine::cutile_gpu_forward::CutileGpuModel::from_quantized(
                        &mut qw, &fwd_cfg,
                    )
                    .unwrap_or_else(|e| panic!("rank {} GPU model: {e}", a.rank)),
                )
            } else {
                None
            };
            #[cfg(feature = "cutile")]
            let fwd = |session: &mut tempura_engine::session::InferenceSession,
                       ep: &mut EpRun<tp_ring::uvwire::UvWire>,
                       toks: &[u32]|
             -> Vec<f32> {
                if let (Some(g), Some(dims)) = (&gpu_model, tp_dims.as_ref()) {
                    tempura_engine::qwen4::forward_qwen4_ep_tp_on_gpu(
                        g, &qw, &fwd_cfg, &q4, session, toks, ep, dims,
                    )
                } else if let Some(dims) = tp_dims.as_ref() {
                    tempura_engine::qwen4::forward_qwen4_ep_tp(
                        &qw, &fwd_cfg, &q4, session, toks, ep, dims,
                    )
                } else {
                    tempura_engine::qwen4::forward_qwen4_ep(&qw, &fwd_cfg, &q4, session, toks, ep)
                }
            };
            #[cfg(not(feature = "cutile"))]
            let fwd = |session: &mut tempura_engine::session::InferenceSession,
                       ep: &mut EpRun<tp_ring::uvwire::UvWire>,
                       toks: &[u32]|
             -> Vec<f32> {
                assert!(!a.gpu, "--gpu requires the cutile feature");
                if let Some(dims) = tp_dims.as_ref() {
                    tempura_engine::qwen4::forward_qwen4_ep_tp(
                        &qw, &fwd_cfg, &q4, session, toks, ep, dims,
                    )
                } else {
                    tempura_engine::qwen4::forward_qwen4_ep(&qw, &fwd_cfg, &q4, session, toks, ep)
                }
            };
            let t0 = Instant::now();
            let logits = fwd(&mut session, &mut ep, &tokens);
            let argmax = report(
                "RANK",
                &logits,
                t0.elapsed(),
                &format!("rank={} world={}", a.rank, a.world),
            );
            let (posted, recv) = ep.wire_bytes();
            println!(
                "EP-GATE WIRE rank={} posted {posted} B recv {recv} B, rank_items={} (load skew across ranks)",
                a.rank,
                ep.rank_items()
            );
            // ROUND 34 — the send-path copy inventory (the measurement):
            // zcp = frames written straight into the composite send
            // slots (ONE payload write); copy = frames materialized +
            // memcpy'd (the copy chain re-wrote the payload 3x past the
            // gather — frame Vec, chunk Vec, slot memcpy).
            {
                let ((zp, zb), (cp, cb)) = ep.wire.a2a_zcp_stats();
                println!(
                    "A2A_ZCP rank={} zcp_posts={zp} zcp_bytes={zb} copy_posts={cp} copy_bytes={cb} payload_copies_eliminated={}",
                    a.rank,
                    3 * zb
                );
            }
            println!("EP-GATE VmHWM rank{} {} KiB", a.rank, vm_hwm_kib());
            let mut last = argmax;
            for _ in 0..a.decode {
                let t1 = Instant::now();
                let logits = fwd(&mut session, &mut ep, &[last]);
                let mut best = f32::NEG_INFINITY;
                for (i, &v) in logits.iter().enumerate() {
                    if v > best {
                        best = v;
                        last = i as u32;
                    }
                }
                println!(
                    "EP-GATE DECODE rank={} t={:.4}s tok={last}",
                    a.rank,
                    t1.elapsed().as_secs_f32()
                );
            }
            let (posted, recv) = ep.wire_bytes();
            println!(
                "EP-GATE WIRE-FINAL rank={} posted {posted} B recv {recv} B items={}",
                a.rank,
                ep.rank_items()
            );
            {
                let ((zp, zb), (cp, cb)) = ep.wire.a2a_zcp_stats();
                println!(
                    "A2A_ZCP-FINAL rank={} zcp_posts={zp} zcp_bytes={zb} copy_posts={cp} copy_bytes={cb} payload_copies_eliminated={}",
                    a.rank,
                    3 * zb
                );
            }
            if a.bench > 0 {
                let mut times = Vec::with_capacity(a.bench);
                for _ in 0..a.bench {
                    let mut s = tempura_engine::session::InferenceSession::new(
                        &fwd_cfg,
                        tempura_engine::trace::TraceLevel::Off,
                        2,
                    );
                    let t = Instant::now();
                    fwd(&mut s, &mut ep, &tokens);
                    times.push(t.elapsed().as_secs_f32());
                }
                times.sort_by(|x, y| x.partial_cmp(y).unwrap());
                println!(
                    "EP-GATE BENCH rank={} prefill {} tokens: median {:.3}s ({:.1} tok/s)",
                    a.rank,
                    a.tokens,
                    times[times.len() / 2],
                    a.tokens as f32 / times[times.len() / 2]
                );
            }
            ep.flush(2000);
        }
        _ => unreachable!(),
    }
}

trait EpFlush {
    fn flush(&mut self, ms: u64);
}
impl<W: tp_ring::alltoall::A2aWire> EpFlush for EpRun<W> {
    fn flush(&mut self, ms: u64) {
        self.wire.flush_grace(ms).ok();
    }
}
