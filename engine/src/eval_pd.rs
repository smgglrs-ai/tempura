//! PD (prefill/decode disaggregation) perplexity: the round-8 quality gate
//! for the p24 network KV transfer.
//!
//! [`crate::eval::perplexity`] scores a corpus teacher-forced through ONE
//! session per chunk. This module runs the SAME scoring shape but splits
//! each chunk at the prefill/scoring boundary: the first half's KV session
//! is shipped through the REAL transfer machinery (wire codecs, page
//! split, assembler hydration — loopback endpoints here, real NIXL/UCX
//! under the `nixl` feature) and teacher-forced scoring continues on the
//! hydrated session. The ppl therefore depends on KV that physically
//! crossed the transfer boundary, at eval scale (hundreds of chunks).
//!
//! The transfer is lossless by design (f16 caches up-convert to the f32
//! wire format and re-encode on the receiving side; the roundtrip is
//! pinned bit-exact), so the gate is EXACT numerical equality of the
//! total NLL against the monolithic [`crate::eval::perplexity`] — any
//! delta is a bug, not a tolerance.

use crate::config::ModelConfig;
use crate::eval::{token_logprob, PplOptions, PplResult};
use crate::kv_cache::PagedKvCache;
use crate::model::InferenceModel;
use crate::net_transfer::{
    header_from_paged_with_state, header_from_session, paged_to_pages, session_to_pages,
    HydratedSession, LoopbackPair, ReceiverState, SessionReceiver, TransferEndpoint, TransferError,
};
use crate::session::{InferenceSession, SessionTransfer};
use crate::trace::TraceLevel;
use std::time::{Duration, Instant};

/// Page block size for the paged arms (the coordinator's PAGE_BLOCK_SIZE).
pub const PD_BLOCK_SIZE: usize = 4;

fn paged_total_pages(config: &ModelConfig) -> usize {
    config.num_attention_layers() * config.max_seq_len.div_ceil(PD_BLOCK_SIZE)
}

/// Teacher-forced corpus perplexity with the KV session shipped across a
/// transfer boundary mid-chunk. Chunking, BOS substitution, scored
/// positions and NLL accumulation replicate [`crate::eval::perplexity`]
/// exactly; the ONLY difference is that after prefilling
/// `chunk[..first+1]` the whole session (KV + position + prefill logits)
/// crosses `wire` and scoring continues on the hydrated session.
///
/// `wire` receives the transfer plus a per-chunk session id and must
/// return the session the receiving side hydrated from those bytes.
pub fn perplexity_pd(
    model: &dyn InferenceModel,
    config: &ModelConfig,
    tokens: &[u32],
    opts: &PplOptions,
    wire: &mut dyn FnMut(SessionTransfer, u64) -> Result<HydratedSession, String>,
) -> Option<PplResult> {
    let n_ctx = opts.n_ctx;
    if tokens.len() < n_ctx || n_ctx < 4 {
        return None;
    }
    let n_chunk_max = tokens.len() / n_ctx;
    let n_chunk = opts.max_chunks.map_or(n_chunk_max, |m| m.min(n_chunk_max));
    let first = n_ctx / 2;

    let t0 = Instant::now();
    let mut nll = 0.0f64;
    let mut count = 0usize;
    let mut nan_steps = 0usize;

    for i in 0..n_chunk {
        if opts.progress {
            eprintln!(
                "  [pd-ppl] chunk {}/{} (nll/count so far: {:.4}/{})",
                i + 1,
                n_chunk,
                nll,
                count
            );
        }
        let start = i * n_ctx;
        let mut chunk = tokens[start..start + n_ctx].to_vec();
        if let Some(b) = opts.bos {
            chunk[0] = b;
        }
        // Prefill side: fresh KV per chunk, exactly like the monolithic
        // eval. The returned logits sit at position `first`.
        let mut session = InferenceSession::new(config, TraceLevel::Off, 0);
        let logits = model.forward(&mut session, &chunk[..first + 1]);
        if logits.iter().any(|v| v.is_nan()) {
            nan_steps += 1;
        }
        // The boundary: the whole session rides the wire (KV pages + the
        // prefill logits in the header); scoring continues on whatever the
        // receiving side hydrated from those bytes.
        let transfer = session.to_transfer_with_logits(logits);
        let hydrated = wire(transfer, i as u64).unwrap_or_else(|e| {
            panic!("pd wire failed on chunk {i}: {e}");
        });
        let mut logits = hydrated.last_logits().to_vec();
        let mut session = hydrated.into_inference_session(config, TraceLevel::Off);

        let mut j = first;
        while j < n_ctx - 1 {
            let lp = token_logprob(&logits, chunk[j + 1] as usize);
            nll += -lp;
            count += 1;
            j += 1;
            if j < n_ctx - 1 {
                logits = model.forward(&mut session, &[chunk[j]]);
                if logits.iter().any(|v| v.is_nan()) {
                    nan_steps += 1;
                }
            }
        }
    }

    let ppl = if count > 0 {
        (nll / count as f64).exp()
    } else {
        f64::NAN
    };
    Some(PplResult {
        nll,
        count,
        ppl,
        chunks: n_chunk,
        nan_steps,
        elapsed_s: t0.elapsed().as_secs_f64(),
        logprobs: Vec::new(),
    })
}

/// Contiguous-path wire over an in-process loopback endpoint: the session's
/// KV is split into pages, serialized through the framed wire format,
/// absorbed by a `PageAssembler` on the other end and re-materialized.
/// `adversarial` ships the pages in REVERSE order with one duplicated
/// page (out-of-order + duplicate absorption, the assembler's contract).
pub struct LoopbackWire {
    pub block_size: usize,
    pub adversarial: bool,
}

impl LoopbackWire {
    pub fn ship(&mut self, t: SessionTransfer, sid: u64) -> Result<HydratedSession, String> {
        let header = header_from_session(&t, self.block_size, sid);
        let mut pages = session_to_pages(&t, self.block_size);
        if self.adversarial {
            pages.reverse();
            let dup = pages[pages.len() - 1].clone();
            pages.push(dup);
        }
        let pair = LoopbackPair::new();
        let (mut tx, rx) = (pair.a, pair.b);
        tx.send_header(&header).map_err(|e| e.to_string())?;
        tx.send_pages(pages).map_err(|e| e.to_string())?;
        let mut rx = SessionReceiver::new(Box::new(rx));
        wait_hydrated(|| rx.step())?;
        Ok(HydratedSession::Contiguous(
            rx.into_session().map_err(|e| e.to_string())?,
        ))
    }
}

/// Paged-path wire (the production p24 protocol shape): the session's KV is
/// staged into a real `PagedKvCache` (append + block table), shipped as
/// logical-block pages, and hydrated block-by-block into a FRESH
/// `PagedKvCache` — the block table is the out-of-order absorption point —
/// and handed to the receiver as a paged-resident session (the quantized
/// forward's paged arm consumes it directly — no contiguous
/// materialization; branch pd-paged-decode).
pub struct PagedLoopbackWire {
    block_size: usize,
    adversarial: bool,
    total_pages: usize,
    max_seq_len: usize,
    config: ModelConfig,
}

impl PagedLoopbackWire {
    pub fn new(config: &ModelConfig, block_size: usize, adversarial: bool) -> Self {
        Self {
            block_size,
            adversarial,
            total_pages: paged_total_pages(config),
            max_seq_len: config.max_seq_len,
            config: config.clone(),
        }
    }

    pub fn ship(&mut self, t: SessionTransfer, sid: u64) -> Result<HydratedSession, String> {
        let mut paged = PagedKvCache::new(&self.config, self.total_pages, self.block_size);
        for layer in 0..t.cache.num_layers {
            paged.append_kv(
                layer,
                &t.cache.k_data[layer],
                &t.cache.v_data[layer],
                t.cache.seq_len,
            );
        }
        paged.advance(t.cache.seq_len);
        let n_state = t.extra.is_some() as u32;
        let header = header_from_paged_with_state(
            &paged,
            t.position,
            t.seed,
            t.last_logits.clone(),
            sid,
            n_state,
        );
        let pair = LoopbackPair::new();
        let (mut tx, rx) = (pair.a, pair.b);
        tx.send_header(&header).map_err(|e| e.to_string())?;
        if self.adversarial {
            // the adversarial arm keeps the owned-page Vec (it must
            // reorder + duplicate pages — assembler robustness, not perf)
            let mut pages = paged_to_pages(&paged);
            if let Some(sp) = crate::net_transfer::state_page_for(&t) {
                pages.push(sp);
            }
            pages.reverse();
            let dup = pages[pages.len() - 1].clone();
            pages.push(dup);
            tx.send_pages(pages).map_err(|e| e.to_string())?;
        } else {
            // ship straight from pool page memory (round 15)
            crate::net_transfer::send_paged_cache_pages(&mut tx, &paged)
                .map_err(|e| e.to_string())?;
            crate::net_transfer::send_extra_state_page(&mut tx, &t)
                .map_err(|e| e.to_string())?;
        }
        let mut rx = crate::net_transfer::PagedSessionReceiver::new(
            Box::new(rx),
            self.total_pages,
            self.max_seq_len,
        );
        wait_hydrated(|| rx.step())?;
        let session = rx.into_paged().map_err(|e| e.to_string())?;
        Ok(HydratedSession::Paged(session))
    }
}

fn wait_hydrated<F: FnMut() -> Result<ReceiverState, TransferError>>(
    mut step: F,
) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if step().map_err(|e| e.to_string())? == ReceiverState::Hydrated {
            return Ok(());
        }
        if Instant::now() > deadline {
            return Err("hydration timed out".into());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

// -- Real NIXL/UCX wires (feature `nixl`) ------------------------------------
//
// One persistent sender + receiver pair for the whole run, sessions
// flushed back-to-back (one session per flush, sequential discipline: each
// session is fully consumed before the next flush, so the round-6 ack
// backpressure never stalls). Routing is the production MultiSessionAssembler.

#[cfg(feature = "nixl")]
mod nixl_wires {
    use crate::config::ModelConfig;
    use crate::net_transfer::{
        header_from_session, send_paged_cache_pages, send_transfer_pages, MultiSessionAssembler,
        PageAssembler, PagedPageAssembler, TransferEndpoint, TransferError,
    };
    use crate::nixl_backend::{model_arena_bytes, MdExchange, NixlReceiver, NixlSender};
    use crate::net_transfer::HydratedSession;
    use crate::session::SessionTransfer;
    use std::time::{Duration, Instant};

    fn drain_until_hydrated(
        receiver: &mut NixlReceiver,
        multi: &mut MultiSessionAssembler<PageAssembler>,
        sid: u64,
    ) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            for ev in receiver.poll().map_err(|e| e.to_string())? {
                multi.apply(ev).map_err(|e| e.to_string())?;
            }
            if multi.is_hydrated(sid) {
                return Ok(());
            }
            if Instant::now() > deadline {
                return Err("nixl hydration timed out".into());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Contiguous sessions over real NIXL/UCX (loopback transport).
    pub struct NixlWire {
        sender: NixlSender,
        receiver: NixlReceiver,
        multi: MultiSessionAssembler<PageAssembler>,
        block_size: usize,
    }

    impl NixlWire {
        pub fn new(config: &ModelConfig, block_size: usize) -> Result<Self, String> {
            let exchange = MdExchange::shared();
            let receiver =
                NixlReceiver::new_sized("pd_eval_rx", &exchange, model_arena_bytes(config))
                    .map_err(|e| e.to_string())?;
            let sender =
                NixlSender::new("pd_eval_tx", "pd_eval_rx", &exchange).map_err(|e| e.to_string())?;
            Ok(Self {
                sender,
                receiver,
                multi: MultiSessionAssembler::new(),
                block_size,
            })
        }

        pub fn ship(&mut self, t: SessionTransfer, sid: u64) -> Result<HydratedSession, String> {
            self.sender
                .send_header(&header_from_session(&t, self.block_size, sid))
                .map_err(|e| e.to_string())?;
            send_transfer_pages(&mut self.sender, &t, self.block_size)
                .map_err(|e| e.to_string())?;
            self.sender.flush().map_err(|e| e.to_string())?;
            drain_until_hydrated(&mut self.receiver, &mut self.multi, sid)?;
            let asm = self.multi.take_session(sid).ok_or("session vanished")?;
            Ok(HydratedSession::Contiguous(
                asm.into_session().map_err(|e: TransferError| e.to_string())?,
            ))
        }
    }

    /// Paged sessions over real NIXL/UCX (loopback transport): the wire
    /// shape the production coordinator uses.
    pub struct NixlPagedWire {
        sender: NixlSender,
        receiver: NixlReceiver,
        multi: MultiSessionAssembler<PagedPageAssembler>,
        total_pages: usize,
        max_seq_len: usize,
        block_size: usize,
    }

    impl NixlPagedWire {
        pub fn new(
            config: &ModelConfig,
            total_pages: usize,
            max_seq_len: usize,
            block_size: usize,
        ) -> Result<Self, String> {
            let exchange = MdExchange::shared();
            let receiver =
                NixlReceiver::new_sized("pd_eval_rxp", &exchange, model_arena_bytes(config))
                    .map_err(|e| e.to_string())?;
            let sender =
                NixlSender::new("pd_eval_txp", "pd_eval_rxp", &exchange).map_err(|e| e.to_string())?;
            Ok(Self {
                sender,
                receiver,
                multi: MultiSessionAssembler::new(),
                total_pages,
                max_seq_len,
                block_size,
            })
        }

        pub fn ship(
            &mut self,
            t: SessionTransfer,
            sid: u64,
            config: &ModelConfig,
        ) -> Result<HydratedSession, String> {
            // stage into a real PagedKvCache exactly like the coordinator's
            // prefill role
            let mut paged =
                crate::kv_cache::PagedKvCache::new(config, self.total_pages, self.block_size);
            for layer in 0..t.cache.num_layers {
                paged.append_kv(
                    layer,
                    &t.cache.k_data[layer],
                    &t.cache.v_data[layer],
                    t.cache.seq_len,
                );
            }
            paged.advance(t.cache.seq_len);
            let n_state = t.extra.is_some() as u32;
            let header = crate::net_transfer::header_from_paged_with_state(
                &paged,
                t.position,
                t.seed,
                t.last_logits.clone(),
                sid,
                n_state,
            );
            self.sender.send_header(&header).map_err(|e| e.to_string())?;
            // ship straight from pool page memory (round 15): identical
            // frames to paged_to_pages + send_pages, no owned-page pass
            send_paged_cache_pages(&mut self.sender, &paged).map_err(|e| e.to_string())?;
            crate::net_transfer::send_extra_state_page(&mut self.sender, &t)
                .map_err(|e| e.to_string())?;
            self.sender.flush().map_err(|e| e.to_string())?;

            let (total_pages, max_seq_len) = (self.total_pages, self.max_seq_len);
            let deadline = Instant::now() + Duration::from_secs(120);
            loop {
                for ev in self.receiver.poll().map_err(|e| e.to_string())? {
                    self.multi
                        .apply_with(ev, |h| {
                            PagedPageAssembler::new(h, total_pages, max_seq_len)
                        })
                        .map_err(|e| e.to_string())?;
                }
                if self.multi.is_hydrated(sid) {
                    break;
                }
                if Instant::now() > deadline {
                    return Err("nixl paged hydration timed out".into());
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            let asm = self.multi.take_session(sid).ok_or("session vanished")?;
            let session = asm.into_paged().map_err(|e| e.to_string())?;
            Ok(HydratedSession::Paged(session))
        }
    }
}

#[cfg(feature = "nixl")]
pub use nixl_wires::{NixlPagedWire, NixlWire};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{perplexity, PplOptions};
    use crate::pipeline::KernelPipeline;
    use crate::TransformerModel;
    use std::collections::HashMap;

    struct RandomWeightLoader {
        tensors: HashMap<String, Vec<f32>>,
    }

    impl RandomWeightLoader {
        fn from_config(config: &ModelConfig, seed: u64) -> Self {
            use rand::rngs::StdRng;
            use rand::{Rng, SeedableRng};

            let mut rng = StdRng::seed_from_u64(seed);
            let h = config.hidden_size;
            let v = config.vocab_size;
            let kv_dim = config.num_kv_heads * config.head_dim;
            let q_dim = config.num_attention_heads * config.head_dim;
            let inter = config.intermediate_size;

            let mut tensors = HashMap::new();
            let mut rand_vec = |size: usize| -> Vec<f32> {
                (0..size).map(|_| rng.random_range(-0.1..0.1)).collect()
            };

            tensors.insert("model.embed_tokens.weight".into(), rand_vec(v * h));
            tensors.insert("model.norm.weight".into(), vec![1.0; h]);
            tensors.insert("lm_head.weight".into(), rand_vec(v * h));

            for i in 0..config.num_layers {
                let prefix = format!("model.layers.{i}");
                tensors.insert(format!("{prefix}.input_layernorm.weight"), vec![1.0; h]);
                tensors.insert(
                    format!("{prefix}.post_attention_layernorm.weight"),
                    vec![1.0; h],
                );
                tensors.insert(
                    format!("{prefix}.self_attn.q_proj.weight"),
                    rand_vec(q_dim * h),
                );
                tensors.insert(
                    format!("{prefix}.self_attn.k_proj.weight"),
                    rand_vec(kv_dim * h),
                );
                tensors.insert(
                    format!("{prefix}.self_attn.v_proj.weight"),
                    rand_vec(kv_dim * h),
                );
                tensors.insert(
                    format!("{prefix}.self_attn.o_proj.weight"),
                    rand_vec(h * q_dim),
                );
                tensors.insert(
                    format!("{prefix}.mlp.gate_proj.weight"),
                    rand_vec(inter * h),
                );
                tensors.insert(format!("{prefix}.mlp.up_proj.weight"), rand_vec(inter * h));
                tensors.insert(
                    format!("{prefix}.mlp.down_proj.weight"),
                    rand_vec(h * inter),
                );
            }

            Self { tensors }
        }
    }

    impl crate::loader::WeightLoader for RandomWeightLoader {
        fn load_tensor(&self, name: &str) -> Result<Vec<f32>, crate::loader::LoadError> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or_else(|| crate::loader::LoadError::MissingTensor(name.to_string()))
        }

        fn tensor_names(&self) -> Vec<String> {
            self.tensors.keys().cloned().collect()
        }
    }

    #[allow(clippy::type_complexity)]
    fn setup() -> (
        ModelConfig,
        std::sync::Arc<
            TransformerModel<
                tempura_kernels::attention::CpuAttentionPrefillTwin,
                tempura_kernels::rmsnorm::CpuRMSNorm,
                tempura_kernels::rope::CpuRoPE,
                tempura_kernels::matmul::CpuMatMul,
                tempura_kernels::sampling::CpuSampler,
            >,
        >,
    ) {
        let config = ModelConfig::tiny_test();
        let pipeline = KernelPipeline::cpu_verified();
        let mut model = TransformerModel::new(config.clone(), pipeline);
        let loader = RandomWeightLoader::from_config(&config, 42);
        model.load_weights(&loader).unwrap();
        (config, std::sync::Arc::new(model))
    }

    // A deterministic pseudo-corpus: enough tokens for 8 chunks of n_ctx=16
    // (8 scored positions per chunk).
    fn corpus(config: &ModelConfig) -> Vec<u32> {
        let mut x: u32 = 12345;
        (0..16 * 8)
            .map(|i| {
                x = x.wrapping_mul(1103515245).wrapping_add(12345 + i as u32);
                x % config.vocab_size as u32
            })
            .collect()
    }

    fn opts() -> PplOptions {
        PplOptions {
            n_ctx: 16,
            max_chunks: Some(8),
            chunk_offset: 0,
            bos: None,
            progress: false,
            collect_logprobs: false,
        }
    }

    #[test]
    fn pd_loopback_ppl_exactly_matches_monolithic() {
        let (config, model) = setup();
        let toks = corpus(&config);
        let mono = perplexity(&*model, &config, &toks, &opts()).expect("mono");
        let pd = perplexity_pd(&*model, &config, &toks, &opts(), &mut |t, sid| {
            let mut w = LoopbackWire {
                block_size: 4,
                adversarial: true,
            };
            w.ship(t, sid)
        })
        .expect("pd");
        assert_eq!(pd.count, mono.count);
        assert_eq!(pd.chunks, mono.chunks);
        assert!(pd.nan_steps == 0 && mono.nan_steps == 0);
        assert!(
            pd.nll.to_bits() == mono.nll.to_bits(),
            "loopback PD nll {:.20e} != mono {:.20e}",
            pd.nll,
            mono.nll
        );
    }

    #[test]
    fn pd_paged_loopback_ppl_exactly_matches_monolithic() {
        let (config, model) = setup();
        let toks = corpus(&config);
        let mono = perplexity(&*model, &config, &toks, &opts()).expect("mono");
        let mut wire = PagedLoopbackWire::new(&config, 4, true);
        let pd =
            perplexity_pd(&*model, &config, &toks, &opts(), &mut |t, sid| wire.ship(t, sid))
                .expect("pd");
        assert_eq!(pd.count, mono.count);
        assert!(
            pd.nll.to_bits() == mono.nll.to_bits(),
            "paged PD nll {:.20e} != mono {:.20e}",
            pd.nll,
            mono.nll
        );
    }
}
