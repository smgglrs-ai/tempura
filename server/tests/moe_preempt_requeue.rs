//! E4 (issue #38): MoE routing under preemption — the preemption-requeue
//! × MoE forward interaction.
//!
//! Coverage-claim verification (2026-12-24, this round, re-derived — the
//! #21 audit had marked the claim UNVERIFIED):
//!   * `server/src/batch.rs` tests (lines 507-812) cover preemption and
//!     swap mechanics, but the scheduler is model-agnostic: it holds NO
//!     expert state anywhere in the crate (grep `expert.*cache` — zero
//!     hits repo-wide).
//!   * `engine/src/moe.rs` tests (lines 252-471) cover the stateless
//!     `moe_ffn` in isolation — no scheduler, no preemption.
//!   * `server/src/engine_task.rs` tests all use the DENSE
//!     `ModelConfig::tiny_test()` model and `BatchScheduler::new(4, 4096,
//!     4)` where max_batch_size == num_slots, which makes
//!     `preempt_lowest_priority` unreachable (allocate_slot only fails
//!     when active < max_batch_size yet all slots are taken — impossible
//!     when the two are equal). Production wiring
//!     (`tempura_server::run_server`) also constructs
//!     `BatchScheduler::new(max_batch_size, max_seq_len, max_batch_size)`.
//!     So NO test — and no production path — had ever driven a preemption
//!     together with a MoE model.
//! VERDICT: coverage claim CONFIRMED, with one correction to the audit's
//! framing: there is no "expert cache state" in this codebase to go
//! stale — `moe_ffn` (engine/src/moe.rs:19-82) recomputes routing from
//! the router logits on every call and expert weights are read-only.
//! The real risk surface is the preemption contract against the MoE
//! forward: a preempted request is requeued with ONLY its original
//! prompt (batch.rs:117) and must regenerate its tokens bit-identically
//! (routing deterministic for the same input, no stale per-request
//! state, no KV double-count), and the engine loop must not corrupt a
//! preempted request's output. These tests pin exactly that, with the
//! real scheduler, the real engine loop and a real (tiny, synthetic)
//! MoE model. `server/src/batch.rs` is NOT modified.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tempura_engine::pipeline::KernelPipeline;
use tempura_engine::session::InferenceSession;
use tempura_engine::trace::TraceLevel;
use tempura_engine::{InferenceModel, ModelConfig};
use tempura_kernels::SamplingParams;
use tempura_server::batch::{BatchScheduler, InferenceRequest, SequenceState};
use tempura_server::engine_task::{EngineEvent, EngineRequest, EngineTask};
use tempura_server::CpuModel;

/// Tiny Mixtral-shaped MoE config (Llama arch -> the `block_sparse_moe`
/// naming forward_quantized routes to, engine/src/model.rs:7956-7985).
fn moe_config() -> ModelConfig {
    let mut cfg = ModelConfig::tiny_test();
    cfg.n_experts = 4;
    cfg.n_experts_used = 2;
    cfg
}

/// Deterministic LCG weights (the engine_task.rs test convention, no
/// rand dependency).
struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 0.2
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

/// A tiny MoE model with typed-f32 quantized weights: the dense backbone
/// (embed/norm/lm_head/attention) from `base_seed`, the ROUTER from
/// `router_seed`, and the EXPERT FFNs from `expert_seed`. Splitting the
/// seeds lets the expert-sensitivity assertion vary ONLY the expert
/// outputs while routing stays identical.
fn make_moe_model(base_seed: u64, router_seed: u64, expert_seed: u64) -> Arc<CpuModel> {
    let cfg = moe_config();
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let n_experts = cfg.n_experts;

    let mut base = Lcg(base_seed);
    let mut router = Lcg(router_seed);
    let mut experts = Lcg(expert_seed);

    let mut t: HashMap<String, Vec<f32>> = HashMap::new();
    t.insert("model.embed_tokens.weight".into(), base.vec(v * h));
    t.insert("model.norm.weight".into(), vec![1.0; h]);
    t.insert("lm_head.weight".into(), base.vec(v * h));
    for l in 0..cfg.num_layers {
        let p = format!("model.layers.{l}");
        t.insert(format!("{p}.input_layernorm.weight"), vec![1.0; h]);
        t.insert(format!("{p}.post_attention_layernorm.weight"), vec![1.0; h]);
        t.insert(format!("{p}.self_attn.q_proj.weight"), base.vec(q_dim * h));
        t.insert(format!("{p}.self_attn.k_proj.weight"), base.vec(kv_dim * h));
        t.insert(format!("{p}.self_attn.v_proj.weight"), base.vec(kv_dim * h));
        t.insert(format!("{p}.self_attn.o_proj.weight"), base.vec(h * q_dim));
        // Dense-FFN weights: the prequant/fallback indexing reads them;
        // with the router present the MoE branch serves the FFN instead.
        t.insert(format!("{p}.mlp.gate_proj.weight"), base.vec(inter * h));
        t.insert(format!("{p}.mlp.up_proj.weight"), base.vec(inter * h));
        t.insert(format!("{p}.mlp.down_proj.weight"), base.vec(h * inter));
        // Router: [n_experts, h]
        t.insert(
            format!("{p}.block_sparse_moe.gate.weight"),
            router.vec(n_experts * h),
        );
        // Experts: gate/up [inter, h], down [h, inter] each
        for e in 0..n_experts {
            t.insert(
                format!("{p}.block_sparse_moe.experts.{e}.gate_proj.weight"),
                experts.vec(inter * h),
            );
            t.insert(
                format!("{p}.block_sparse_moe.experts.{e}.up_proj.weight"),
                experts.vec(inter * h),
            );
            t.insert(
                format!("{p}.block_sparse_moe.experts.{e}.down_proj.weight"),
                experts.vec(h * inter),
            );
        }
    }

    let mut qw = tempura_engine::weights::QuantizedWeights::empty();
    for (name, data) in &t {
        qw.insert_f32(name.clone(), data.clone());
    }
    let mut model = CpuModel::new(cfg, KernelPipeline::cpu_verified());
    model.quantized_weights = Some(qw);
    Arc::new(model)
}

fn moe_prompt(n: usize, vocab: u32) -> Vec<u32> {
    let mut s = 0x0123_4567_89AB_CDEFu64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as u32) % vocab
        })
        .collect()
}

/// Greedy argmax (total order, deterministic) — the same greedy the
/// engine loop applies at temperature 0.
fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

/// The preemption state-loss cycle a requeued request must survive:
/// preemption drops ALL engine state (batch.rs reconstructs the request
/// from the original prompt only), so readmission re-prefills the same
/// prompt and re-decodes. This pins that cycle bit-identically on the
/// MoE forward and asserts exact KV accounting (no double-count).
#[test]
fn moe_forward_state_loss_cycle_is_bit_deterministic() {
    let model = make_moe_model(42, 7, 99);
    let cfg = model.config();
    let prompt = moe_prompt(12, cfg.vocab_size as u32);

    let run = || -> (Vec<Vec<f32>>, Vec<u32>) {
        let mut session = InferenceSession::new(cfg, TraceLevel::Off, 42);
        let mut logits_hist = Vec::new();
        let mut tokens = Vec::new();
        let mut logits = model.forward(&mut session, &prompt);
        assert_eq!(session.position, prompt.len());
        assert_eq!(session.cache.seq_len, prompt.len(), "prefill KV exact");
        logits_hist.push(logits.clone());
        for step in 0..8usize {
            let tok = argmax(&logits);
            tokens.push(tok);
            logits = model.forward(&mut session, &[tok]);
            assert_eq!(session.position, prompt.len() + step + 1);
            assert_eq!(
                session.cache.seq_len,
                prompt.len() + step + 1,
                "decode KV grows by exactly one per step (no double-count)"
            );
            logits_hist.push(logits.clone());
        }
        (logits_hist, tokens)
    };

    let (hist1, tokens1) = run();
    let (hist2, tokens2) = run();
    assert_eq!(tokens1, tokens2, "greedy tokens identical across the cycle");
    assert!(
        tokens1.iter().all(|&t| (t as usize) < cfg.vocab_size),
        "tokens in vocab"
    );
    for (i, (a, b)) in hist1.iter().zip(hist2.iter()).enumerate() {
        assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "logits at step {i} bit-identical across the state-loss cycle \
             (routing deterministic for the same input, no stale state)"
        );
    }

    // Non-vacuity: the expert path actually serves the forward. Vary
    // ONLY the expert weights (router identical -> same expert
    // selection) and the logits must move; if the dense fallback were
    // serving, expert weights could not influence the output.
    let other = make_moe_model(42, 7, 1234);
    let mut s = InferenceSession::new(cfg, TraceLevel::Off, 42);
    let l_other = other.forward(&mut s, &prompt);
    assert_ne!(
        hist1[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        l_other.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "expert weights must flow to the logits (MoE branch live, not the dense fallback)"
    );
}

/// Scheduler mechanics at the preemption boundary, with MoE-shaped
/// requests: the requeued request carries ONLY the original prompt
/// (state loss), the remaining budget is preserved (max_new_tokens
/// minus generated), and conservation holds (no drops, no duplicates)
/// across the preempt/requeue/readmit cycle.
#[test]
fn scheduler_preempt_requeue_preserves_prompt_and_budget() {
    let mut scheduler = BatchScheduler::new(4, 4096, 1); // max_batch > slots -> preemption reachable
    let r1_prompt = moe_prompt(5, 256);
    let r1 = InferenceRequest {
        id: "r1".into(),
        token_ids: r1_prompt.clone(),
        max_new_tokens: 10,
        temperature: 0.0,
        top_p: 1.0,
        priority: 5,
    };
    scheduler.submit(r1);
    scheduler.admit_new_requests();
    assert_eq!(scheduler.active_count(), 1);
    assert_eq!(scheduler.allocated_slot_count(), 1);

    // r1 makes decode progress before the contention event.
    scheduler.active_sequences_mut()[0].generated_tokens = vec![7, 8];

    let r2 = InferenceRequest {
        id: "r2".into(),
        token_ids: moe_prompt(3, 256),
        max_new_tokens: 4,
        temperature: 0.0,
        top_p: 1.0,
        priority: 5,
    };
    scheduler.submit(r2);
    let admitted = scheduler.admit_new_requests();
    assert_eq!(admitted.len(), 1, "r2 admitted");
    assert_eq!(admitted[0].request_id, "r2");
    assert_eq!(scheduler.preempted_count(), 1, "r1 was preempted");
    assert_eq!(scheduler.active_count(), 1, "one slot stays occupied");
    // Conservation across the preemption.
    assert_eq!(
        scheduler.active_count() + scheduler.pending_count() + scheduler.preempted_count(),
        2,
        "no request dropped or duplicated"
    );

    // r2 finishes; r1 must come back from the preempted queue with the
    // ORIGINAL prompt (full state loss) and the REMAINING budget.
    scheduler.complete_sequence("r2");
    assert_eq!(scheduler.allocated_slot_count(), 0);
    let readmitted = scheduler.admit_new_requests();
    assert_eq!(readmitted.len(), 1, "r1 readmitted");
    assert_eq!(readmitted[0].request_id, "r1");
    assert_eq!(readmitted[0].token_ids, r1_prompt, "requeue keeps only the prompt");
    assert_eq!(readmitted[0].position, 0, "readmitted from position 0");
    assert_eq!(readmitted[0].state, SequenceState::Prefill);
    assert_eq!(
        readmitted[0].max_new_tokens, 8,
        "budget carried: 10 requested minus 2 generated before preemption"
    );
    assert_eq!(scheduler.preempted_count(), 0, "preempted queue drained");
    assert_eq!(scheduler.active_count(), 1);
}

/// End-to-end: the real engine loop, a real preemption-capable scheduler
/// (max_batch_size > num_slots — the only shape in which
/// preempt_lowest_priority can fire; production uses equal values) and a
/// real MoE model. With one slot and two requests, B can only ever be
/// admitted by preempting A (allocate_slot returns None ->
/// preempt_lowest_priority), so both requests completing is structural
/// proof the preempt/requeue cycle ran. The contract under test: the
/// contended request's token stream is EXACTLY the uncontended
/// baseline's — preemption must not corrupt the MoE forward's outputs
/// (no stale state, no double-count, routing deterministic).
#[tokio::test]
async fn engine_loop_preemption_with_moe_matches_uncontended() {
    let model: Arc<dyn InferenceModel> = make_moe_model(42, 7, 99);
    let vocab = model.config().vocab_size as u32;

    let prompt_a = moe_prompt(12, vocab);
    let prompt_b = moe_prompt(9, vocab);
    const MAX_NEW_A: usize = 16;
    const MAX_NEW_B: usize = 5;

    let (engine_tx, engine_rx) = tokio::sync::mpsc::channel::<EngineRequest>(16);
    let scheduler = Arc::new(Mutex::new(BatchScheduler::new(4, 4096, 1)));
    let task = EngineTask::new(
        model.clone(),
        None,
        engine_rx,
        scheduler.clone(),
    );
    tokio::task::spawn_blocking(move || task.run());

    // Contended run: A first, B right behind it. With one slot, B's
    // admission preempts A; the next admission preempts B; the cycle
    // repeats while both make progress (the CPU loop steps every live
    // session each tick).
    let (tx_a, mut rx_a) = tokio::sync::mpsc::channel::<EngineEvent>(64);
    engine_tx
        .send(EngineRequest {
            id: "contended-a".into(),
            token_ids: prompt_a.clone(),
            max_new_tokens: MAX_NEW_A,
            params: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            eos_token: None,
            seed: 42,
            cache_salt: None,
            response_tx: tx_a,
        })
        .await
        .unwrap();
    let (tx_b, mut rx_b) = tokio::sync::mpsc::channel::<EngineEvent>(64);
    engine_tx
        .send(EngineRequest {
            id: "contended-b".into(),
            token_ids: prompt_b.clone(),
            max_new_tokens: MAX_NEW_B,
            params: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            eos_token: None,
            seed: 42,
            cache_salt: None,
            response_tx: tx_b,
        })
        .await
        .unwrap();

    let mut tokens_a = Vec::new();
    let mut done_a = false;
    let mut tokens_b = Vec::new();
    let mut done_b = false;
    // Direct observation of the preemption cycle: the scheduler is
    // shared, so poll it while the run is in flight. The ping-pong
    // leaves preempted_count == 1 from each admission that preempted
    // until the next admission drains it -- most of every tick's wall
    // time while both requests are contending.
    let mut observed_preemptions = 0usize;
    let mut poll = tokio::time::interval(std::time::Duration::from_micros(200));
    // Collect both streams concurrently so neither channel's buffer
    // backpressures the engine (try_send on a full channel would drop
    // events and hang the loop's retire path).
    loop {
        tokio::select! {
            _ = poll.tick(), if !done_a || !done_b => {
                if let Ok(s) = scheduler.lock() {
                    observed_preemptions =
                        observed_preemptions.max(s.preempted_count());
                }
            }
            Some(ev) = rx_a.recv(), if !done_a => {
                match ev {
                    EngineEvent::Token(t) => tokens_a.push(t),
                    EngineEvent::Error(e) => panic!("contended-a failed: {e}"),
                    EngineEvent::Done => done_a = true,
                }
            }
            Some(ev) = rx_b.recv(), if !done_b => {
                match ev {
                    EngineEvent::Token(t) => tokens_b.push(t),
                    EngineEvent::Error(e) => panic!("contended-b failed: {e}"),
                    EngineEvent::Done => done_b = true,
                }
            }
            else => break,
        }
    }

    assert!(
        observed_preemptions >= 1,
        "the contended run must actually preempt (observed {observed_preemptions}) \
         -- otherwise this test is vacuous"
    );

    assert_eq!(tokens_a.len(), MAX_NEW_A, "A emitted its full budget");
    assert_eq!(tokens_b.len(), MAX_NEW_B, "B emitted its full budget");
    assert!(
        tokens_a.iter().all(|&t| t < vocab) && tokens_b.iter().all(|&t| t < vocab),
        "all tokens in vocab"
    );

    // Uncontended baseline: same model, same prompt, fresh engine task,
    // no contention. Greedy (temperature 0) => the baseline trajectory
    // must equal the contended one bit-for-bit.
    let (base_tx, base_rx) = tokio::sync::mpsc::channel::<EngineRequest>(16);
    let base_sched = Arc::new(Mutex::new(BatchScheduler::new(4, 4096, 1)));
    let base_task = EngineTask::new(model, None, base_rx, base_sched);
    tokio::task::spawn_blocking(move || base_task.run());

    let (tx_base, mut rx_base) = tokio::sync::mpsc::channel::<EngineEvent>(64);
    base_tx
        .send(EngineRequest {
            id: "baseline-a".into(),
            token_ids: prompt_a,
            max_new_tokens: MAX_NEW_A,
            params: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            eos_token: None,
            seed: 42,
            cache_salt: None,
            response_tx: tx_base,
        })
        .await
        .unwrap();

    let mut baseline_a = Vec::new();
    let mut done_base = false;
    while !done_base {
        match rx_base.recv().await.expect("baseline stream open") {
            EngineEvent::Token(t) => baseline_a.push(t),
            EngineEvent::Error(e) => panic!("baseline-a failed: {e}"),
            EngineEvent::Done => done_base = true,
        }
    }
    assert_eq!(baseline_a.len(), MAX_NEW_A);

    assert_eq!(
        tokens_a, baseline_a,
        "the preempted/requeued MoE request must reproduce the uncontended \
         greedy trajectory exactly (no stale state, no double-count, routing \
         deterministic for the same input)"
    );
}
