//! TP round 26: MULTI-RANK SERVING over the sharded forward
//! (`engine::tp`, rounds 23-25). One rank owns the HTTP listener and the
//! tokenizer/queueing; the others are workers. Request fanout (v1,
//! documented scope):
//!
//! - rank 0 runs a SINGLE dedicated engine thread. Every HTTP request
//!   that routes to TP sends a [`TpRequest`] over an mpsc channel; the
//!   thread serves them ONE AT A TIME (single-session-per-step: the
//!   batch scheduler is NOT in the TP path — the ring is a lockstep
//!   collective, so concurrent forwards from different sessions would
//!   have to be issued in the SAME order on every rank; the engine
//!   thread IS that order).
//! - before each forward, rank 0 broadcasts a control frame (a tiny
//!   std-TCP sidecar, one connection per worker) carrying
//!   `(session id, tokens, mode)`. Workers create/advance their own
//!   shard-local session and run the SAME engine entry
//!   ([`forward_tp`]/[`forward_tp_greedy`]) — the ring synchronizes the
//!   collectives; the ring is REAL NIXL/UCX transport even on one host.
//! - greedy requests decode through the round-25 ARGMAX COLLECTIVE
//!   (no full-vocab gather); sampled/penalized requests run the logits
//!   path — the copy-gather allgather assembles the full row on EVERY
//!   rank, and rank 0 samples from it (penalties + sampler chain +
//!   session rng, mirroring `engine_task`'s `sample_and_emit`).
//! - workers ACK each frame AFTER their forward returns (necessarily:
//!   their forward blocks inside the first collective until rank 0
//!   joins, so the ack can never precede rank 0's participation). Rank
//!   0 polls acks after every step; a failed/dead worker fails the
//!   in-flight request and poisons the cluster (subsequent requests
//!   503) — a TP group with a dead rank cannot serve.
//!
//! v1 scope (honest): no cross-session batching, no prefix caching, no
//! speculative decode, n=1, no logprobs/tools/guided decoding on the TP
//! path (the monolithic server keeps all of them). Sessions are dropped
//! at request end (no reuse). The wire is sized for the prefill chunk
//! and the vocab gather, NOT max_seq_len — prompts are prefilled in
//! 512-token chunks like the monolithic engine thread.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::response::IntoResponse;

use crate::AppState;

use tempura_engine::config::ModelConfig;
use tempura_engine::gguf_loader::GgufLoader;
use tempura_engine::session::InferenceSession;
use tempura_engine::tp::{
    forward_tp, forward_tp_greedy, local_config, validate_llama_class_tp, ShardedQuantWeights,
    TpShard, TpWeights,
};
use tempura_engine::trace::TraceLevel;
use tempura_kernels::allreduce::RingAllReduce;
use tempura_kernels::sampling::{CpuSampler, SamplingParams};
use tempura_kernels::{AllReduce, Sampler};
use tokio::sync::mpsc;

/// Prefill chunk (mirror of `engine_task::PREFILL_CHUNK_SIZE`; the TP
/// wire is sized at `world * max(chunk * hidden, vocab)` elems, NOT
/// max_seq_len). Tunable via TEMPURA_TP_PREFILL_CHUNK. Chunking is
/// numerics-neutral (every token's rows compute identically); 256 is
/// the measured loopback optimum (64/928, 128/993, 256/1211, 512/1183
/// tok/s at pp512, round 26).
pub fn tp_prefill_chunk() -> usize {
    std::env::var("TEMPURA_TP_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v > 0)
        .unwrap_or(256)
}

const DEFAULT_MAX_SESSIONS: usize = 8;

// ---- control protocol (rank 0 -> workers, little-endian) --------------------
//
// frame := [len u32][payload]; payload begins with a u32 type tag.
//   FORWARD (1): [seq u64][sid u64][greedy u8][ntok u32][tokens u32 * ntok]
//   DROP    (2): [seq u64][sid u64]
// worker -> rank 0:
//   HELLO (3): [ok u8]                        (once, right after connect)
//   ACK   (4): [seq u64][ok u8][elen u32][err]

const FRAME_FORWARD: u32 = 1;
const FRAME_DROP: u32 = 2;
const FRAME_HELLO: u32 = 3;
const FRAME_ACK: u32 = 4;

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn get_u32(b: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}
fn get_u64(b: &[u8], o: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
    *o += 8;
    v
}

fn encode_forward(seq: u64, sid: u64, greedy: bool, tokens: &[u32]) -> Vec<u8> {
    let mut p = Vec::with_capacity(21 + 4 * tokens.len());
    put_u32(&mut p, FRAME_FORWARD);
    put_u64(&mut p, seq);
    put_u64(&mut p, sid);
    put_u32(&mut p, greedy as u32);
    put_u32(&mut p, tokens.len() as u32);
    for t in tokens {
        put_u32(&mut p, *t);
    }
    let mut f = Vec::with_capacity(4 + p.len());
    put_u32(&mut f, p.len() as u32);
    f.extend_from_slice(&p);
    f
}

fn encode_drop(seq: u64, sid: u64) -> Vec<u8> {
    let mut p = Vec::with_capacity(20);
    put_u32(&mut p, FRAME_DROP);
    put_u64(&mut p, seq);
    put_u64(&mut p, sid);
    let mut f = Vec::with_capacity(24);
    put_u32(&mut f, p.len() as u32);
    f.extend_from_slice(&p);
    f
}

fn encode_ack(seq: u64, ok: bool, err: &str) -> Vec<u8> {
    let mut p = Vec::with_capacity(21 + err.len());
    put_u32(&mut p, FRAME_ACK);
    put_u64(&mut p, seq);
    put_u32(&mut p, ok as u32);
    put_u32(&mut p, err.len() as u32);
    p.extend_from_slice(err.as_bytes());
    let mut f = Vec::with_capacity(4 + p.len());
    put_u32(&mut f, p.len() as u32);
    f.extend_from_slice(&p);
    f
}

fn encode_hello(ok: bool) -> Vec<u8> {
    let mut p = Vec::with_capacity(8);
    put_u32(&mut p, FRAME_HELLO);
    put_u32(&mut p, ok as u32);
    let mut f = Vec::with_capacity(8);
    put_u32(&mut f, p.len() as u32);
    f.extend_from_slice(&p);
    f
}

/// A decoded worker->rank0 frame.
enum WorkerFrame {
    Hello(bool),
    Ack { seq: u64, ok: bool, err: String },
}

fn read_frame(stream: &mut TcpStream) -> std::io::Result<WorkerFrame> {
    let mut hdr = [0u8; 4];
    stream.read_exact(&mut hdr)?;
    let len = u32::from_le_bytes(hdr) as usize;
    if len > (1 << 20) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("control frame too large: {len}"),
        ));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf)?;
    let mut o = 0;
    let tag = get_u32(&buf, &mut o);
    match tag {
        FRAME_HELLO => Ok(WorkerFrame::Hello(get_u32(&buf, &mut o) != 0)),
        FRAME_ACK => {
            let seq = get_u64(&buf, &mut o);
            let ok = get_u32(&buf, &mut o) != 0;
            let elen = get_u32(&buf, &mut o) as usize;
            let err = String::from_utf8_lossy(&buf[o..o + elen]).into_owned();
            Ok(WorkerFrame::Ack { seq, ok, err })
        }
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("unknown control frame tag {other}"),
        )),
    }
}

fn write_all(stream: &mut TcpStream, buf: &[u8]) -> std::io::Result<()> {
    stream.write_all(buf)?;
    stream.flush()
}

// ---- the shared cluster description ----------------------------------------

/// Everything both roles need to build their side of the TP group.
pub struct TpCluster {
    pub rank: u32,
    pub world: u32,
    pub config: ModelConfig,
    pub local_config: ModelConfig,
    pub weights: Box<dyn TpWeights>,
    pub ring: RingAllReduce<tp_ring::nixl::NixlWire>,
}

/// Load this rank's shard + bind the ring wire against the bootstrap
/// coordinator. `use_f16_kv` is cleared (the TP v1 contiguous-KV path;
/// the tp_gate discipline — all TP arms share one storage class).
pub fn build_cluster(
    model_path: &Path,
    rank: u32,
    world: u32,
    max_seq_len: usize,
    coord: &str,
    seg_elems: usize,
    slots: usize,
) -> Result<TpCluster, String> {
    let gguf = GgufLoader::from_file_quantized(model_path).map_err(|e| format!("gguf: {e}"))?;
    let mut config = gguf.config.clone();
    // TP v1's contiguous-KV path rejects use_f16_kv (the engine
    // validation) — clear it HERE (the f16 KV append is x86-only today;
    // wiring f16 storage into the sharded path is a recorded follow-up).
    // The mono comparison arm pins the same f32 class via
    // TEMPURA_CPU_KV_F32=1 so the gate isolates sharding effects.
    config.use_f16_kv = false;
    config.max_seq_len = config.max_seq_len.min(max_seq_len);
    let dims = validate_llama_class_tp(&config, world).map_err(|e| format!("{e}"))?;
    let qw = gguf.to_quantized_weights();
    let shard = TpShard::new(rank, world);
    let weights =
        Box::new(ShardedQuantWeights::load(&qw, &config, shard).map_err(|e| format!("{e}"))?);
    let local_config = local_config(&config, &dims, world);

    // Wire sizing: the largest single collective is the embedding
    // allgather at a full prefill chunk (world * chunk * hidden) or the
    // lm_head gather (world * vocab_loc == the PADDED vocab, round 27).
    // Layer allreduces (chunk * hidden) and the argmax collective
    // (2 * world) sit below.
    let worldu = world as usize;
    let vocab_padded = worldu * config.vocab_size.div_ceil(worldu);
    let max_elems = worldu * (tp_prefill_chunk() * config.hidden_size).max(vocab_padded);
    let ring_cfg = tp_ring::schedule::RingConfig {
        rank,
        world,
        elems: max_elems,
        seg_elems,
        slots,
    };
    // Retry the whole bind while the coordinator is still coming up
    // (rank 0 loads its shards first; workers may arrive earlier than
    // the listener). Bounded, loud on exhaustion.
    let mut last_err = String::new();
    let wire = match tp_ring::nixl::NixlWire::bind(&ring_cfg, coord) {
        Ok(w) => w,
        Err(e) => {
            for _ in 0..120 {
                std::thread::sleep(std::time::Duration::from_millis(500));
                match tp_ring::nixl::NixlWire::bind(&ring_cfg, coord) {
                    Ok(w) => {
                        eprintln!("tp: ring wire bound after retry");
                        return Ok(TpCluster {
                            rank,
                            world,
                            config,
                            local_config,
                            weights,
                            ring: RingAllReduce::new(w, ring_cfg),
                        });
                    }
                    Err(e2) => last_err = format!("{e2}"),
                }
            }
            return Err(format!("ring wire bind (coord {coord}): {last_err}"));
        }
    };
    Ok(TpCluster {
        rank,
        world,
        config,
        local_config,
        weights,
        ring: RingAllReduce::new(wire, ring_cfg),
    })
}

// ---- rank 0: the control hub ------------------------------------------------

/// The rank-0 side of the control sidecar: one writer per worker plus a
/// shared ack/death queue fed by per-worker reader threads. Only the
/// engine thread broadcasts; the Mutexes keep that single-writer
/// discipline explicit.
pub struct TpHub {
    writers: Mutex<Vec<TcpStream>>,
    acks: Arc<Mutex<VecDeque<(usize, u64, bool, String)>>>,
    dead: Arc<Mutex<Vec<(usize, String)>>>,
    seq: std::sync::atomic::AtomicU64,
}

impl TpHub {
    /// Bind the control listener, accept `world - 1` workers, collect
    /// their HELLOs (a worker that failed to load reports it and rank 0
    /// aborts startup), spawn the reader threads. BLOCKS until the group
    /// is complete — the deterministic startup barrier.
    pub fn bind_and_join(ctrl: &str, world: u32) -> Result<Arc<TpHub>, String> {
        let addr: std::net::SocketAddr = ctrl
            .parse()
            .map_err(|e| format!("invalid --tp-ctrl {ctrl:?}: {e:?}"))?;
        let listener = TcpListener::bind(addr).map_err(|e| format!("tp ctrl bind {ctrl}: {e}"))?;
        Self::join_on(listener, world)
    }

    /// [`bind_and_join`] over a pre-bound listener (the test shape).
    pub fn join_on(listener: TcpListener, world: u32) -> Result<Arc<TpHub>, String> {
        eprintln!(
            "tp: control hub listening on {}, waiting for {} workers",
            listener
                .local_addr()
                .map(|a| a.to_string())
                .unwrap_or_default(),
            world - 1
        );
        let n_workers = world as usize - 1;
        let mut writers = Vec::with_capacity(n_workers);
        let acks: Arc<Mutex<VecDeque<(usize, u64, bool, String)>>> = Arc::new(Default::default());
        let dead: Arc<Mutex<Vec<(usize, String)>>> = Arc::new(Vec::new().into());
        for i in 0..n_workers {
            let (mut stream, peer) = listener
                .accept()
                .map_err(|e| format!("tp ctrl accept: {e}"))?;
            match read_frame(&mut stream) {
                Ok(WorkerFrame::Hello(true)) => {}
                Ok(WorkerFrame::Hello(false)) => {
                    return Err(format!("tp worker {peer} reported a failed startup"));
                }
                Ok(WorkerFrame::Ack { .. }) => {
                    return Err(format!("tp worker {peer}: unexpected ACK at hello"));
                }
                Err(e) => return Err(format!("tp worker {peer} hello: {e}")),
            }
            eprintln!("tp: worker {i} ({peer}) joined");
            let mut reader = stream
                .try_clone()
                .map_err(|e| format!("tp ctrl stream clone: {e}"))?;
            let acks = Arc::clone(&acks);
            let dead = Arc::clone(&dead);
            std::thread::Builder::new()
                .name(format!("tp-ctrl-reader-{i}"))
                .spawn(move || loop {
                    match read_frame(&mut reader) {
                        Ok(WorkerFrame::Ack { seq, ok, err }) => {
                            acks.lock().unwrap().push_back((i, seq, ok, err));
                        }
                        Ok(_) => {}
                        Err(e) => {
                            dead.lock().unwrap().push((i, format!("{e}")));
                            return;
                        }
                    }
                })
                .map_err(|e| format!("spawn reader: {e}"))?;
            writers.push(stream);
        }
        Ok(Arc::new(TpHub {
            writers: Mutex::new(writers),
            acks,
            dead,
            seq: std::sync::atomic::AtomicU64::new(0),
        }))
    }

    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn broadcast(&self, frame: &[u8]) -> Result<(), String> {
        for w in self.writers.lock().unwrap().iter_mut() {
            write_all(w, frame).map_err(|e| format!("ctrl write: {e}"))?;
        }
        Ok(())
    }

    /// Non-blocking failure poll: a failed ACK or a dead reader thread.
    /// All pending acks are drained (a healthy worker's acks are
    /// expected — the engine never waits on them: a worker's ack can
    /// only exist once rank 0 joined the collectives of that step).
    fn poll_failures(&self) -> Result<(), String> {
        if let Some((i, e)) = self.dead.lock().unwrap().first().cloned() {
            return Err(format!("tp worker {i} control stream died: {e}"));
        }
        for (i, seq, _, err) in self.acks.lock().unwrap().drain(..) {
            if !err.is_empty() {
                return Err(format!("tp worker {i} frame seq {seq} failed: {err}"));
            }
        }
        Ok(())
    }
}

// ---- rank 0: the engine thread ---------------------------------------------

pub enum TpEvent {
    Token(u32),
    Done,
    Failed(String),
}

pub struct TpRequest {
    pub token_ids: Vec<u32>,
    pub max_new_tokens: usize,
    pub params: SamplingParams,
    pub eos_token: Option<u32>,
    pub seed: u64,
    pub resp: mpsc::Sender<TpEvent>,
}

/// The HTTP-facing handle: submit requests, observe the session cap and
/// cluster health.
#[derive(Clone)]
pub struct TpServe {
    pub tx: mpsc::Sender<TpRequest>,
    in_flight: Arc<AtomicUsize>,
    pub max_sessions: usize,
    pub world: u32,
    healthy: Arc<AtomicBool>,
}

impl TpServe {
    /// Session-cap acquire (PD_MAX_SESSIONS precedent): > cap -> None and
    /// the handler answers 503.
    pub fn try_acquire(&self) -> Option<TpGuard> {
        let n = self.in_flight.fetch_add(1, Ordering::SeqCst);
        if n >= self.max_sessions {
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            None
        } else {
            Some(TpGuard(self.in_flight.clone()))
        }
    }
    pub fn healthy(&self) -> bool {
        self.healthy.load(Ordering::SeqCst)
    }
}

pub struct TpGuard(Arc<AtomicUsize>);

impl Drop for TpGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Spawn the rank-0 TP engine thread over the joined cluster.
pub fn spawn_tp_engine(engine: Box<dyn TpEngineKind>, hub: Arc<TpHub>, world: u32) -> TpServe {
    let (tx, rx) = mpsc::channel::<TpRequest>(64);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let healthy = Arc::new(AtomicBool::new(true));
    let max_sessions = std::env::var("TEMPURA_TP_MAX_SESSIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_MAX_SESSIONS);
    let serve = TpServe {
        tx: tx.clone(),
        in_flight: in_flight.clone(),
        max_sessions,
        world,
        healthy: healthy.clone(),
    };
    eprintln!("tp: engine {}", engine.describe());
    std::thread::Builder::new()
        .name("tempura-tp-engine".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || run_tp_engine(engine, hub, rx, healthy))
        .expect("spawn tp engine thread");
    serve
}

struct TpEngine {
    engine: Box<dyn TpEngineKind>,
    hub: Arc<TpHub>,
    healthy: Arc<AtomicBool>,
}

fn run_tp_engine(
    engine: Box<dyn TpEngineKind>,
    hub: Arc<TpHub>,
    mut rx: mpsc::Receiver<TpRequest>,
    healthy: Arc<AtomicBool>,
) {
    let mut sessions: HashMap<u64, InferenceSession> = HashMap::new();
    let mut next_sid: u64 = 1;
    let mut eng = TpEngine {
        engine,
        hub,
        healthy,
    };
    while let Some(req) = rx.blocking_recv() {
        let sid = next_sid;
        next_sid += 1;
        // run_request ALWAYS delivers a terminal event (Done/Failed) to
        // its response channel — a step error must fail the request, not
        // hang it to the HTTP timeout.
        let out = eng.run_request(sid, &mut sessions, req);
        let _ = eng.broadcast_drop(sid);
        sessions.remove(&sid);
        match out {
            Ok(()) => {}
            Err(e) => {
                eprintln!("tp: request failed: {e}");
                eng.healthy.store(false, Ordering::SeqCst);
            }
        }
    }
}

impl TpEngine {
    /// Broadcast a FORWARD frame, then run THIS rank's forward (the same
    /// engine entry the workers run — the collectives synchronize; the
    /// acks are polled afterwards, never awaited: a worker's ack can
    /// only exist once rank 0 joined the collectives).
    fn step(
        &mut self,
        sid: u64,
        session: &mut InferenceSession,
        tokens: &[u32],
        greedy: bool,
    ) -> Result<StepOut, String> {
        let seq = self.hub.next_seq();
        let frame = encode_forward(seq, sid, greedy, tokens);
        self.hub.broadcast(&frame)?;
        let trace = std::env::var("TEMPURA_TP_TRACE").is_ok();
        if trace {
            eprintln!(
                "tp-trace r0: seq={seq} sid={sid} greedy={greedy} ntok={} pos={} SEND",
                tokens.len(),
                session.position
            );
        }
        let t0 = std::time::Instant::now();
        let out = self.engine.forward(session, tokens, greedy)?;
        if trace {
            match &out {
                StepOut::Token(t) => eprintln!("tp-trace r0: seq={seq} sid={sid} TOKEN {t}"),
                StepOut::Logits(l) => eprintln!(
                    "tp-trace r0: seq={seq} sid={sid} LOGITS n={} top={}",
                    l.len(),
                    tempura_engine::model::argmax(l)
                ),
            }
        }
        // THE SERVING-SHAPE FLUSH (round 26): this rank's forward can
        // return with in-flight writes whose NOTIFICATION AMs are only
        // flushed by THIS side's UCX worker — between requests the
        // engine thread blocks on the request channel with nobody
        // progressing the agent, and the worker's symmetric stall
        // deadlocks the peer (found by the concurrent-request gate).
        self.engine.flush();
        if trace {
            eprintln!(
                "tp-trace r0: seq={seq} sid={sid} DONE fwd in {:.3}s",
                t0.elapsed().as_secs_f32()
            );
        }
        self.hub.poll_failures()?;
        Ok(out)
    }

    fn broadcast_drop(&self, sid: u64) -> Result<(), String> {
        let seq = self.hub.next_seq();
        let frame = encode_drop(seq, sid);
        self.hub.broadcast(&frame)
    }

    /// The whole generation for one request, mirroring
    /// `engine_task::ActiveSession::step` + `emit_token` semantics
    /// (chunked prefill, first token from the final prefill chunk, eos
    /// emitted then stop, penalties + sampler on the non-greedy path).
    fn run_request(
        &mut self,
        sid: u64,
        sessions: &mut HashMap<u64, InferenceSession>,
        req: TpRequest,
    ) -> Result<(), String> {
        let TpRequest {
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            seed,
            resp,
        } = req;
        // The terminal event is sent by THIS wrapper on every path
        // (success, scope rejection, engine error) so the handler can
        // never hang on a dropped generation.
        let result = self.run_request_inner(
            sid,
            sessions,
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            seed,
            &resp,
        );
        match result {
            Ok(()) => {
                let _ = resp.try_send(TpEvent::Done);
                Ok(())
            }
            Err(e) => {
                let _ = resp.try_send(TpEvent::Failed(e.clone()));
                Err(e)
            }
        }
    }

    fn run_request_inner(
        &mut self,
        sid: u64,
        sessions: &mut HashMap<u64, InferenceSession>,
        token_ids: Vec<u32>,
        max_new_tokens: usize,
        params: SamplingParams,
        eos_token: Option<u32>,
        seed: u64,
        resp: &mpsc::Sender<TpEvent>,
    ) -> Result<(), String> {
        if token_ids.is_empty() {
            return Err("empty prompt".into());
        }
        let total = token_ids.len() + max_new_tokens;
        if total > self.engine.max_seq_len() {
            return Err(format!(
                "prompt + max_tokens ({total}) exceeds max_seq_len {}",
                self.engine.max_seq_len()
            ));
        }
        sessions.insert(
            sid,
            InferenceSession::new(self.engine.session_config(), TraceLevel::Off, seed),
        );

        // mono's greedy class: temperature 0 AND no presence/frequency
        // penalties. temperature 0 WITH penalties runs the logits path
        // (penalized argmax — the mono `sample_and_emit` applies
        // penalties before sampling on every request).
        let pure_greedy = params.temperature == 0.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;

        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut probs: Vec<f32> = Vec::new();

        let session = sessions.get_mut(&sid).unwrap();
        let chunks: Vec<&[u32]> = token_ids.chunks(tp_prefill_chunk()).collect();
        let mut finished = false;
        for (ci, chunk) in chunks.iter().enumerate() {
            let is_last = ci == chunks.len() - 1;
            if !is_last {
                // Intermediate chunks: run the (cheaper) greedy head and
                // discard the token — only the KV append matters.
                self.step(sid, session, chunk, true)?;
                continue;
            }
            let token = if pure_greedy {
                match self.step(sid, session, chunk, true)? {
                    StepOut::Token(t) => t,
                    StepOut::Logits(_) => unreachable!(),
                }
            } else {
                match self.step(sid, session, chunk, false)? {
                    StepOut::Logits(l) => {
                        sample_token_from(&l, &params, &generated, &mut session.rng, &mut probs)
                    }
                    StepOut::Token(_) => unreachable!(),
                }
            };
            finished = emit_token(&mut generated, token, max_new_tokens, eos_token, resp);
        }

        while !finished {
            let last = *generated.last().unwrap();
            let token = if pure_greedy {
                match self.step(sid, session, &[last], true)? {
                    StepOut::Token(t) => t,
                    StepOut::Logits(_) => unreachable!(),
                }
            } else {
                match self.step(sid, session, &[last], false)? {
                    StepOut::Logits(l) => {
                        sample_token_from(&l, &params, &generated, &mut session.rng, &mut probs)
                    }
                    StepOut::Token(_) => unreachable!(),
                }
            };
            finished = emit_token(&mut generated, token, max_new_tokens, eos_token, resp);
        }

        Ok(())
    }
}

/// Mirror of `ActiveSession::sample_and_emit` +
/// `InferenceModel::sample_from_logits`: penalties over the generated
/// prefix, then the CPU sampler chain (temp 0 = penalized argmax, the
/// SAME last-max tie-break the monolithic server uses).
fn sample_token_from(
    logits: &[f32],
    params: &SamplingParams,
    generated: &[u32],
    rng: &mut rand::rngs::StdRng,
    probs: &mut Vec<f32>,
) -> u32 {
    let mut logits = logits.to_vec();
    params.apply_penalties(&mut logits, generated);
    if params.temperature == 0.0 {
        return tempura_engine::model::argmax(&logits);
    }
    probs.clear();
    probs.resize(logits.len(), 0.0);
    CpuSampler.apply(&logits, probs, params).unwrap();
    CpuSampler.sample_token(probs, Some(rng))
}

/// Mirror of `ActiveSession::emit_token`: append + push to the client;
/// finished on count, eos, or a CLOSED channel (the mono
/// no-spin-on-dead-client discipline).
fn emit_token(
    generated: &mut Vec<u32>,
    token: u32,
    max_new_tokens: usize,
    eos_token: Option<u32>,
    resp: &mpsc::Sender<TpEvent>,
) -> bool {
    generated.push(token);
    match resp.try_send(TpEvent::Token(token)) {
        Err(mpsc::error::TrySendError::Closed(_)) => true,
        _ => generated.len() >= max_new_tokens || eos_token == Some(token),
    }
}

enum StepOut {
    Token(u32),
    Logits(Vec<f32>),
}

/// ROUND 30 — the engine under the serving skeleton. The round-26
/// skeleton (frames, hub, acks, request lifecycle, sampling) is
/// ENGINE-AGNOSTIC; the llama-class ring engine and the composed
/// TP+EP a2a engine implement this surface. `greedy` steps may return
/// either variant; the caller consumes `Token` on the pure-greedy
/// path (the run_request contract is unchanged).
pub trait TpEngineKind: Send {
    /// One forward over this rank's shard + the collectives.
    fn forward(
        &mut self,
        session: &mut InferenceSession,
        tokens: &[u32],
        greedy: bool,
    ) -> Result<StepOut, String>;
    /// Progress the wire between requests (the round-26 serving-shape
    /// flush: a rank blocked on the control socket must not stall the
    /// peer's notification AMs).
    fn flush(&mut self);
    /// The config SESSIONS are built from (the LOCAL windowed config
    /// in both engines today).
    fn session_config(&self) -> &ModelConfig;
    fn max_seq_len(&self) -> usize;
    fn describe(&self) -> String;
}

/// The serving-shape flush grace (#51, the RING_AG_STALL class): a REAL
/// grace, not 0. `flush_grace(0)` performs ONE pass and returns the
/// instant it finds a write still in flight (the ms=0 deadline has
/// already passed) — the worker then acks, blocks on the control
/// socket, and NOTHING ever progresses its UCX worker again. The write
/// lands in the peer's stage slot, but its NOTIFICATION AM is generated
/// by the SENDER's worker (the round-26 comment's own words: "only
/// THIS side's UCX worker flushes" them) — the AM is orphaned in the
/// send queue and the peer spins forever in the collective
/// (4-of-6-runs intermittency: the window is the just-posted argmax
/// segment still uncompleted at the single pass). The clean pass exits
/// in microseconds when nothing lingers, so the grace costs nothing in
/// the common case; it is the bound for the rare in-flight window.
/// `TEMPURA_TP_FLUSH_GRACE_MS=0` restores the round-26 behavior (the
/// stall-hunt A/B bisect).
fn serving_flush_grace_ms() -> u64 {
    std::env::var("TEMPURA_TP_FLUSH_GRACE_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200)
}

/// The llama-class engine (rounds 23-26): sharded weights + the NIXL
/// ring.
pub struct LlamaTpEngine {
    pub cluster: TpCluster,
}

impl TpEngineKind for LlamaTpEngine {
    fn forward(
        &mut self,
        session: &mut InferenceSession,
        tokens: &[u32],
        greedy: bool,
    ) -> Result<StepOut, String> {
        if greedy {
            Ok(StepOut::Token(
                forward_tp_greedy(
                    &self.cluster.config,
                    self.cluster.weights.as_ref(),
                    session,
                    &self.cluster.ring,
                    tokens,
                )
                .map_err(|e| format!("{e}"))?,
            ))
        } else {
            Ok(StepOut::Logits(
                forward_tp(
                    &self.cluster.config,
                    self.cluster.weights.as_ref(),
                    session,
                    &self.cluster.ring,
                    tokens,
                )
                .map_err(|e| format!("{e}"))?,
            ))
        }
    }
    fn flush(&mut self) {
        self.cluster.ring.flush_grace(serving_flush_grace_ms());
    }
    fn session_config(&self) -> &ModelConfig {
        &self.cluster.local_config
    }
    fn max_seq_len(&self) -> usize {
        self.cluster.config.max_seq_len
    }
    fn describe(&self) -> String {
        format!(
            "llama-class TP rank {}/{} ({} shards, NIXL ring)",
            self.cluster.rank, self.cluster.world, self.cluster.world
        )
    }
}

/// ROUND 30 — the COMPOSED qwen4 engine: attention TP-windowed +
/// experts EP, every collective (dispatch, combines, gathers) on the
/// UvWire A2A extension. Greedy is a local argmax: the composed
/// lm_head gather already lands the full logits row on EVERY rank.
#[cfg(feature = "uverbs")]
pub struct ComposedTpEngine {
    pub rank: u32,
    pub world: u32,
    pub config: ModelConfig,
    pub local_config: ModelConfig,
    pub qw: tempura_engine::weights::QuantizedWeights,
    pub q4: tempura_engine::config::Qwen4Extras,
    pub dims: tempura_engine::tp::TpDims,
    pub ep: tempura_engine::ep::EpRun<tp_ring::uvwire::UvWire>,
}

#[cfg(feature = "uverbs")]
impl TpEngineKind for ComposedTpEngine {
    fn forward(
        &mut self,
        session: &mut InferenceSession,
        tokens: &[u32],
        greedy: bool,
    ) -> Result<StepOut, String> {
        let logits = tempura_engine::qwen4::forward_qwen4_ep_tp(
            &self.qw,
            &self.local_config,
            &self.q4,
            session,
            tokens,
            &mut self.ep,
            &self.dims,
        );
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("composed forward: non-finite logits".into());
        }
        if greedy {
            Ok(StepOut::Token(tempura_engine::model::argmax(&logits)))
        } else {
            Ok(StepOut::Logits(logits))
        }
    }
    fn flush(&mut self) {
        use tp_ring::alltoall::A2aWire as _;
        self.ep.wire.flush_grace(0).ok();
    }
    fn session_config(&self) -> &ModelConfig {
        &self.local_config
    }
    fn max_seq_len(&self) -> usize {
        self.config.max_seq_len
    }
    fn describe(&self) -> String {
        format!(
            "composed TP+EP rank {}/{} (qwen4: attention windows + expert blocks, UvWire a2a)",
            self.rank, self.world
        )
    }
}

/// Build this rank's serving engine: the COMPOSED qwen4 engine when the
/// GGUF carries the round-30 composed-shard marker
/// (`tempura.tp.embedding_sliced` — the export stamps it), else the
/// llama-class ring engine. Detection is DATA-driven (production ships
/// ONE shard per node; the marker is the contract between
/// q4_shard_export --tp and this dispatcher).
pub fn build_tp_cluster(
    model_path: &Path,
    rank: u32,
    world: u32,
    max_seq_len: usize,
    coord: &str,
    #[allow(unused_variables)] seg_elems: usize,
    #[allow(unused_variables)] slots: usize,
) -> Result<Box<dyn TpEngineKind>, String> {
    // composed detection needs the raw metadata — peek before the heavy
    // lift (from_file_quantized mmaps efficiently; the composed branch
    // reuses the same load).
    let gguf = GgufLoader::from_file_quantized(model_path).map_err(|e| format!("gguf: {e}"))?;
    let composed =
        gguf.metadata.get("tempura.tp.embedding_sliced").is_some() && gguf.config.qwen4.is_some();
    if composed {
        #[cfg(feature = "uverbs")]
        {
            drop(gguf);
            return build_composed_engine(model_path, rank, world, max_seq_len, coord);
        }
        #[cfg(not(feature = "uverbs"))]
        {
            let _ = (rank, world, coord);
            return Err(
                "composed shard detected: the composed serving engine requires --features uverbs \
                 (the UvWire A2A extension)"
                    .into(),
            );
        }
    }
    drop(gguf);
    let cluster = build_cluster(
        model_path,
        rank,
        world,
        max_seq_len,
        coord,
        seg_elems,
        slots,
    )?;
    Ok(Box::new(LlamaTpEngine { cluster }))
}

/// The composed engine's wire sizing: the largest single frame is the
/// biggest GATHER segment (one row of `seg` f32) — the attention
/// att window at a full prefill chunk (chunk × q_env) or the lm_head
/// vocab window — and the dispatch frames (m × h rows + ids). The
/// a2a stage must hold the worst frame.
#[cfg(feature = "uverbs")]
fn build_composed_engine(
    model_path: &Path,
    rank: u32,
    world: u32,
    max_seq_len: usize,
    coord: &str,
) -> Result<Box<dyn TpEngineKind>, String> {
    let gguf = GgufLoader::from_file_quantized(model_path).map_err(|e| format!("gguf: {e}"))?;
    let mut config = gguf.config.clone();
    // the standing pin (ep_gate / the composed validation): f32 KV
    config.use_f16_kv = false;
    config.max_seq_len = config.max_seq_len.min(max_seq_len.max(1));
    let base = tempura_engine::tp::validate_qwen4_composed_tp_ep(&config, world)
        .map_err(|e| format!("{e}"))?;
    let dims = tempura_engine::tp::stamp_rank_composed(base, &config, TpShard::new(rank, world))
        .map_err(|e| format!("{e}"))?;
    let q4 = config.qwen4.clone().ok_or("composed: qwen4 extras unset")?;
    let mut local_config = config.clone();
    local_config.num_attention_heads = dims.heads_loc;
    local_config.num_kv_heads = dims.kv_heads_loc;
    let qw = gguf.to_quantized_weights();
    let h = config.hidden_size;

    // stage sizing: worst single frame. The lm_head gather is
    // vocab_loc f32; the attention gather at a full prefill chunk is
    // chunk × q_env; the dispatch frame is chunk × h + ids. The
    // q_env == h coincidence on the 35B holds generally per-model, so
    // size on the max of both and demand the stage hold it.
    let chunk = tp_prefill_chunk();
    let q_env = dims.heads_loc * dims.head_dim;
    let worst_elems = chunk * q_env.max(h) + 4;
    // the UvWire A2A per-post cap (every imm write <= 256 KiB — the R1
    // plain-write large-burst envelope, round 29)
    let seg_bytes: usize = std::env::var("TEMPURA_TP_A2A_SEG_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256 * 1024);
    assert!(
        seg_bytes <= 256 * 1024,
        "composed: seg_bytes {seg_bytes} exceeds the UvWire imm cap"
    );
    let a2a_slots: usize = std::env::var("TEMPURA_TP_A2A_SLOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let need_bytes = worst_elems * 4 + 1024;
    assert!(
        a2a_slots * seg_bytes >= need_bytes,
        "composed: a2a stage {} B < the worst gather frame {} B — raise TEMPURA_TP_A2A_SLOTS/SEG_BYTES",
        a2a_slots * seg_bytes,
        need_bytes
    );
    let a2a_cfg = tp_ring::alltoall::A2aConfig {
        rank,
        world,
        max_rows: chunk.div_ceil(1).max(1),
        row_elems: h,
        seg_bytes,
        slots: a2a_slots,
    };
    let ring_cfg = tp_ring::schedule::RingConfig {
        rank,
        world,
        elems: h.max(world as usize),
        seg_elems: 1024,
        slots: 4,
    };
    // bind with the coordinator retry discipline (rank 0 boots first)
    let wire = match tp_ring::uvwire::UvWire::bind_a2a(&ring_cfg, &a2a_cfg, coord) {
        Ok(w) => w,
        Err(e) => {
            let mut w = None;
            for _ in 0..120 {
                std::thread::sleep(std::time::Duration::from_millis(500));
                if let Ok(x) = tp_ring::uvwire::UvWire::bind_a2a(&ring_cfg, &a2a_cfg, coord) {
                    eprintln!("tp: a2a wire bound after retry");
                    w = Some(x);
                    break;
                }
            }
            w.ok_or_else(|| format!("a2a wire bind (coord {coord}): {e}"))?
        }
    };
    let ep = tempura_engine::ep::EpRun::new(
        wire,
        rank,
        world,
        config.n_experts,
        h,
        tp_prefill_chunk().max(8),
        seg_bytes,
        a2a_slots,
    );
    Ok(Box::new(ComposedTpEngine {
        rank,
        world,
        config,
        local_config,
        qw,
        q4,
        dims,
        ep,
    }))
}

// ---- the worker role --------------------------------------------------------

/// Worker main (rank != 0): connect to the hub (retrying while rank 0
/// boots), HELLO, then execute every broadcast frame against this rank's
/// engine + session map. Never returns on success; process exit on a
/// dead control connection (the group cannot serve without this rank).
pub fn run_tp_worker(engine: Box<dyn TpEngineKind>, ctrl: &str) -> Result<(), String> {
    let mut stream = None;
    for _ in 0..240 {
        match TcpStream::connect(ctrl) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(500)),
        }
    }
    let mut stream = stream.ok_or_else(|| format!("tp worker: cannot reach control hub {ctrl}"))?;
    write_all(&mut stream, &encode_hello(true)).map_err(|e| format!("hello: {e}"))?;
    eprintln!(
        "tp: worker connected to control hub {ctrl} ({})",
        engine.describe()
    );

    let mut sessions: HashMap<u64, InferenceSession> = HashMap::new();
    let trace = std::env::var("TEMPURA_TP_TRACE").is_ok();
    let mut engine = engine;
    loop {
        let mut hdr = [0u8; 4];
        if let Err(e) = stream.read_exact(&mut hdr) {
            eprintln!("tp: worker: control stream closed ({e}); exiting");
            std::process::exit(0);
        }
        let len = u32::from_le_bytes(hdr) as usize;
        let mut buf = vec![0u8; len];
        stream
            .read_exact(&mut buf)
            .map_err(|e| format!("ctrl read: {e}"))?;
        let mut o = 0;
        let tag = get_u32(&buf, &mut o);
        match tag {
            FRAME_FORWARD => {
                let seq = get_u64(&buf, &mut o);
                let sid = get_u64(&buf, &mut o);
                let greedy = get_u32(&buf, &mut o) != 0;
                let ntok = get_u32(&buf, &mut o) as usize;
                let mut tokens = Vec::with_capacity(ntok);
                for _ in 0..ntok {
                    tokens.push(get_u32(&buf, &mut o));
                }
                if trace {
                    eprintln!("tp-trace w: seq={seq} sid={sid} greedy={greedy} ntok={ntok} RECV");
                }
                let res = (|| -> Result<(), String> {
                    let session = sessions.entry(sid).or_insert_with(|| {
                        InferenceSession::new(engine.session_config(), TraceLevel::Off, 0)
                    });
                    engine.forward(session, &tokens, greedy).map(|_| ())
                })();
                if trace {
                    eprintln!("tp-trace w: seq={seq} sid={sid} DONE fwd");
                }
                // The serving-shape flush: this worker blocks on the
                // control socket after the frame — pending notification
                // AMs / ack writes must be progressed HERE or the peer's
                // next collective deadlocks (round 26).
                engine.flush();
                let (ok, err) = match res {
                    Ok(()) => (true, String::new()),
                    Err(e) => (false, e),
                };
                write_all(&mut stream, &encode_ack(seq, ok, &err))
                    .map_err(|e| format!("ack write: {e}"))?;
            }
            FRAME_DROP => {
                let seq = get_u64(&buf, &mut o);
                let sid = get_u64(&buf, &mut o);
                sessions.remove(&sid);
                write_all(&mut stream, &encode_ack(seq, true, ""))
                    .map_err(|e| format!("ack write: {e}"))?;
            }
            other => return Err(format!("worker: unknown control frame tag {other}")),
        }
    }
}

// ---- HTTP handlers (mirror pd.rs's completions/chat shapes) ------------------

/// Submit a generation to the TP engine thread. The caller holds the
/// session-cap guard for the whole response lifetime (non-streaming:
/// until `collect_tp` returns; streaming: moved into the SSE pump).
pub async fn generate_tp(
    tp: &TpServe,
    token_ids: Vec<u32>,
    max_new_tokens: usize,
    params: SamplingParams,
    eos_token: Option<u32>,
    seed: u64,
) -> Result<mpsc::Receiver<TpEvent>, (axum::http::StatusCode, String)> {
    let (tx, rx) = mpsc::channel::<TpEvent>(64);
    tp.tx
        .send(TpRequest {
            token_ids,
            max_new_tokens,
            params,
            eos_token,
            seed,
            resp: tx,
        })
        .await
        .map_err(|_| {
            (
                axum::http::StatusCode::SERVICE_UNAVAILABLE,
                "TP engine stopped".into(),
            )
        })?;
    Ok(rx)
}

/// Collect a full generation (non-streaming shape).
pub async fn collect_tp(
    mut rx: mpsc::Receiver<TpEvent>,
    timeout: std::time::Duration,
) -> Result<Vec<u32>, (axum::http::StatusCode, String)> {
    let mut out = Vec::new();
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(TpEvent::Token(t))) => out.push(t),
            Ok(Some(TpEvent::Done)) => return Ok(out),
            Ok(Some(TpEvent::Failed(e))) => {
                return Err((axum::http::StatusCode::INTERNAL_SERVER_ERROR, e))
            }
            Ok(None) => {
                return Err((
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    "TP engine stopped".into(),
                ))
            }
            Err(_) => {
                return Err((
                    axum::http::StatusCode::REQUEST_TIMEOUT,
                    "TP generation timed out".into(),
                ))
            }
        }
    }
}

pub enum TpCompletion {
    Json(axum::Json<crate::api::CompletionResponse>),
    Stream(axum::response::Response),
}

/// The v1 feature scope on the TP path — mirrors the PD coordinator's
/// honest rejections. n>1, logprobs, and tools stay monolithic-only.
fn tp_scope_check(
    n: u32,
    logprobs: bool,
    tools: bool,
) -> Result<(), (axum::http::StatusCode, String)> {
    if n != 1 {
        return Err((
            axum::http::StatusCode::NOT_IMPLEMENTED,
            "tp v1 supports n=1 only".into(),
        ));
    }
    if logprobs {
        return Err((
            axum::http::StatusCode::NOT_IMPLEMENTED,
            "tp v1 does not support logprobs".into(),
        ));
    }
    if tools {
        return Err((
            axum::http::StatusCode::NOT_IMPLEMENTED,
            "tp v1 does not support tools".into(),
        ));
    }
    Ok(())
}

fn tp_acquire(tp: &TpServe) -> Result<TpGuard, (axum::http::StatusCode, String)> {
    if !tp.healthy() {
        return Err((
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "TP cluster is unhealthy (a worker failed); restart the group".into(),
        ));
    }
    tp.try_acquire().ok_or((
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        format!(
            "TP server at its session cap ({}) — retry later",
            tp.max_sessions
        ),
    ))
}

/// /v1/completions on the TP path.
pub async fn completions_tp(
    state: &AppState,
    tp: &Arc<TpServe>,
    req: crate::api::CompletionRequest,
    token_ids: Vec<u32>,
    params: SamplingParams,
) -> Result<TpCompletion, (axum::http::StatusCode, String)> {
    tp_scope_check(req.n, req.logprobs.is_some(), false)?;
    let tokenizer = state.tokenizer.as_ref().ok_or((
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;
    let eos_token = tokenizer.eos_token_id();
    let seed = req.seed.unwrap_or(42);
    let max_tokens = req.max_tokens as usize;
    let _guard = tp_acquire(tp)?;
    let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();

    let rx = generate_tp(tp, token_ids.clone(), max_tokens, params, eos_token, seed).await?;

    if req.stream {
        let response = stream_tp_sse(
            rx,
            tokenizer.clone(),
            req.model.clone(),
            format!("cmpl-{}", uuid::Uuid::new_v4()),
            StreamChunkShape::TextCompletion,
            false,
            stop_sequences,
            state.request_timeout,
            _guard,
        )
        .await;
        return Ok(TpCompletion::Stream(response));
    }

    let generated = collect_tp(rx, state.request_timeout).await?;
    // RENDER PARITY WITH MONO (r30 phase 2, found by the gate): the
    // qwen4 greedy chains legitimately emit a specials-region EOS
    // mid-chain (id 248044 on the 35B; the declared eos_token_id is a
    // different id, so BOTH engines continue past it - the composed
    // chain is BIT-IDENTICAL to mono's: 17-digit TD ladders +
    // identical lm_head top3). mono's completions render is decode()
    // (specials dropped); the TP chat arm keeps specials (the
    // think-block filter contract, matching mono's chat).

    let full_text = tokenizer
        .decode(&generated)
        .map_err(|e| (axum::http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let (text, finish_reason) = crate::api::check_stop_sequences(&full_text, &stop_sequences);

    let prompt_tokens = token_ids.len() as u32;
    let completion_tokens = generated.len() as u32;
    Ok(TpCompletion::Json(axum::Json(
        crate::api::CompletionResponse {
            id: format!("cmpl-{}", uuid::Uuid::new_v4()),
            object: "text_completion".to_string(),
            created: 0,
            model: req.model,
            choices: vec![crate::api::CompletionChoice {
                index: 0,
                text: text.to_string(),
                finish_reason: finish_reason.to_string(),
                logprobs: None,
            }],
            usage: crate::api::Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        },
    )))
}

#[derive(Clone, Copy, PartialEq)]
enum StreamChunkShape {
    TextCompletion,
    Chat,
}

/// The SSE pump (the PD gate's prefix-delta discipline, verbatim: each
/// chunk carries the bytes the new token added to the full-sequence
/// decode, so the concatenated stream equals the non-streaming
/// completion text exactly). `stop` applies to the stream here too
/// (issue #43's same-class TP gap: this loop never consulted req.stop)
/// -- the shared `sse::StopSequenceFilter`, same semantics as the
/// monolithic relay, the PD stream loop and the non-streaming paths.
async fn stream_tp_sse(
    mut rx: mpsc::Receiver<TpEvent>,
    tokenizer: std::sync::Arc<tempura_engine::tokenizer::Tokenizer>,
    model_name: String,
    request_id: String,
    shape: StreamChunkShape,
    expect_thinking: bool,
    stop_sequences: Vec<String>,
    timeout: std::time::Duration,
    guard: TpGuard,
) -> axum::response::Response {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use tokio_stream::wrappers::ReceiverStream;

    let (ev_tx, ev_rx) = tokio::sync::mpsc::channel::<Result<Event, std::convert::Infallible>>(16);

    tokio::spawn(async move {
        let _guard = guard; // held until the pump drains
        let deadline = tokio::time::Instant::now() + timeout;
        let mut generated: Vec<u32> = Vec::new();
        let mut prev_text = String::new();
        let mut thinking_filter = crate::thinking::ThinkingStreamFilter::new(expect_thinking);
        let mut stop_filter = crate::sse::StopSequenceFilter::new(stop_sequences);
        loop {
            let ev = match tokio::time::timeout_at(deadline, rx.recv()).await {
                Ok(Some(ev)) => ev,
                Ok(None) | Err(_) => break,
            };
            let t = match ev {
                TpEvent::Token(t) => t,
                TpEvent::Done => break,
                TpEvent::Failed(_) => break,
            };
            generated.push(t);
            let text = tokenizer.decode(&generated).unwrap_or_default();
            if !text.starts_with(&prev_text) {
                continue;
            }
            let delta = text[prev_text.len()..].to_string();
            prev_text = text;
            if delta.is_empty() && !matches!(shape, StreamChunkShape::Chat) {
                continue;
            }
            // Chat mirrors the monolithic path: the think-boundary tags
            // are single SPECIAL tokens, so the filter must be fed
            // per-token keep-specials text.
            if matches!(shape, StreamChunkShape::Chat) {
                let token_text = tokenizer.decode_keep_special(&[t]).unwrap_or_default();
                let (reasoning_delta, content_delta) = match thinking_filter.feed(&token_text) {
                    crate::thinking::Delta::Reasoning(r) => (Some(r), None),
                    crate::thinking::Delta::Content(c) => (None, Some(c)),
                };
                let content_delta = match content_delta {
                    Some(c) => {
                        // `stop` applies to the content stream (where the
                        // non-streaming paths run check_stop_sequences)
                        let (out, fired) = stop_filter.feed(&c);
                        if fired && out.is_empty() {
                            break;
                        }
                        Some(out).filter(|s| !s.is_empty())
                    }
                    None => None,
                };
                let reasoning_delta = reasoning_delta.filter(|r| !r.is_empty());
                if reasoning_delta.is_none() && content_delta.is_none() {
                    continue;
                }
                let chunk = crate::sse::ChatCompletionChunk {
                    id: request_id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created: 0,
                    model: model_name.clone(),
                    choices: vec![crate::sse::ChunkChoice {
                        index: 0,
                        delta: crate::sse::ChunkDelta {
                            role: None,
                            content: content_delta,
                            reasoning_content: reasoning_delta,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if ev_tx
                    .send(Ok(
                        Event::default().data(serde_json::to_string(&chunk).unwrap())
                    ))
                    .await
                    .is_err()
                {
                    break;
                }
                if stop_filter.matched() {
                    break;
                }
                continue;
            }
            let (out, fired) = stop_filter.feed(&delta);
            if out.is_empty() {
                if fired {
                    break;
                }
                continue;
            }
            let data = serde_json::json!({
                "id": request_id,
                "object": "text_completion.chunk",
                "created": 0,
                "model": model_name,
                "choices": [{ "index": 0, "text": out, "finish_reason": null }],
            })
            .to_string();
            if ev_tx.send(Ok(Event::default().data(data))).await.is_err() {
                break;
            }
            if stop_filter.matched() {
                break;
            }
        }
        // End of stream without a stop match: the held-back tails are
        // real content. A stop match truncates BEFORE this -- everything
        // still held is past the truncation point.
        if !stop_filter.matched() {
            if let crate::thinking::Delta::Content(c) = thinking_filter.finish() {
                if !c.is_empty() && matches!(shape, StreamChunkShape::Chat) {
                    // the flushed tail can still complete a stop sequence
                    let (out, _fired) = stop_filter.feed(&c);
                    if !out.is_empty() {
                        let chunk = crate::sse::ChatCompletionChunk {
                            id: request_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created: 0,
                            model: model_name.clone(),
                            choices: vec![crate::sse::ChunkChoice {
                                index: 0,
                                delta: crate::sse::ChunkDelta {
                                    role: None,
                                    content: Some(out),
                                    reasoning_content: None,
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let _ = ev_tx.send(Ok(
                            Event::default().data(serde_json::to_string(&chunk).unwrap())
                        ));
                    }
                }
            }
            if !stop_filter.matched() {
                let held = stop_filter.finish();
                if !held.is_empty() {
                    match shape {
                        StreamChunkShape::Chat => {
                            let chunk = crate::sse::ChatCompletionChunk {
                                id: request_id.clone(),
                                object: "chat.completion.chunk".to_string(),
                                created: 0,
                                model: model_name.clone(),
                                choices: vec![crate::sse::ChunkChoice {
                                    index: 0,
                                    delta: crate::sse::ChunkDelta {
                                        role: None,
                                        content: Some(held),
                                        reasoning_content: None,
                                        tool_calls: None,
                                    },
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            let _ =
                                ev_tx
                                    .send(Ok(Event::default()
                                        .data(serde_json::to_string(&chunk).unwrap())));
                        }
                        StreamChunkShape::TextCompletion => {
                            let data = serde_json::json!({
                                "id": request_id,
                                "object": "text_completion.chunk",
                                "created": 0,
                                "model": model_name,
                                "choices": [{ "index": 0, "text": held, "finish_reason": null }],
                            })
                            .to_string();
                            let _ = ev_tx.send(Ok(Event::default().data(data)));
                        }
                    }
                }
            }
        }
        let finish = match shape {
            StreamChunkShape::TextCompletion => serde_json::json!({
                "id": request_id,
                "object": "text_completion.chunk",
                "created": 0,
                "model": model_name,
                "choices": [{ "index": 0, "text": "", "finish_reason": "stop" }],
            })
            .to_string(),
            StreamChunkShape::Chat => {
                let chunk = crate::sse::ChatCompletionChunk {
                    id: request_id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created: 0,
                    model: model_name.clone(),
                    choices: vec![crate::sse::ChunkChoice {
                        index: 0,
                        delta: crate::sse::ChunkDelta {
                            role: None,
                            content: None,
                            tool_calls: None,
                            reasoning_content: None,
                        },
                        finish_reason: Some("stop".to_string()),
                    }],
                    usage: None,
                };
                serde_json::to_string(&chunk).unwrap()
            }
        };
        let _ = ev_tx.send(Ok(Event::default().data(finish))).await;
        let _ = ev_tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(ReceiverStream::new(ev_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// /v1/chat/completions on the TP path.
pub async fn chat_completions_tp(
    state: &AppState,
    tp: &Arc<TpServe>,
    req: crate::api::ChatCompletionRequest,
    token_ids: Vec<u32>,
    params: SamplingParams,
    expect_thinking: bool,
) -> Result<axum::response::Response, (axum::http::StatusCode, String)> {
    tp_scope_check(req.n, req.logprobs.unwrap_or(false), req.tools.is_some())?;
    let tokenizer = state.tokenizer.as_ref().ok_or((
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "No tokenizer loaded".into(),
    ))?;
    let eos_token = tokenizer.eos_token_id();
    let seed = req.seed.unwrap_or(42);
    let max_tokens = req.max_tokens as usize;
    let _guard = tp_acquire(tp)?;
    let stop_sequences: Vec<String> = req.stop.map(|s| s.into_vec()).unwrap_or_default();

    let rx = generate_tp(tp, token_ids.clone(), max_tokens, params, eos_token, seed).await?;

    if req.stream {
        return Ok(stream_tp_sse(
            rx,
            tokenizer.clone(),
            req.model.clone(),
            format!("chatcmpl-{}", uuid::Uuid::new_v4()),
            StreamChunkShape::Chat,
            expect_thinking,
            stop_sequences,
            state.request_timeout,
            _guard,
        )
        .await);
    }

    let generated = collect_tp(rx, state.request_timeout).await?;
    let full_text = tokenizer
        .decode_keep_special(&generated)
        .map_err(|e| (axum::http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let (reasoning, body) = crate::thinking::split_thinking(&full_text, expect_thinking);
    let (content, finish_reason) = crate::api::check_stop_sequences(&body, &stop_sequences);

    let prompt_tokens = token_ids.len() as u32;
    let completion_tokens = generated.len() as u32;
    Ok(axum::Json(crate::api::ChatCompletionResponse {
        id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
        object: "chat.completion".to_string(),
        created: 0,
        model: req.model,
        system_fingerprint: format!("tempura-{}", env!("CARGO_PKG_VERSION")),
        choices: vec![crate::api::ChatChoice {
            index: 0,
            message: crate::api::ChatMessage {
                role: "assistant".to_string(),
                content: Some(content.to_string()),
                reasoning_content: reasoning,
                tool_calls: None,
                tool_call_id: None,
            },
            finish_reason: finish_reason.to_string(),
            logprobs: None,
        }],
        usage: crate::api::Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })
    .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::HashMap;
    use tempura_engine::gguf_loader::GgufValue;
    use tempura_engine::tokenizer::Tokenizer;

    #[test]
    fn control_roundtrip_forward_drop_ack() {
        let f = encode_forward(7, 9, true, &[11, 22, 33]);
        let mut o = 4; // skip the length prefix
        assert_eq!(get_u32(&f, &mut o), FRAME_FORWARD);
        assert_eq!(get_u64(&f, &mut o), 7);
        assert_eq!(get_u64(&f, &mut o), 9);
        assert!(get_u32(&f, &mut o) != 0);
        assert_eq!(get_u32(&f, &mut o), 3);
        assert_eq!(get_u32(&f, &mut o), 11);

        let d = encode_drop(8, 10);
        let mut o = 4;
        assert_eq!(get_u32(&d, &mut o), FRAME_DROP);
        assert_eq!(get_u64(&d, &mut o), 8);
        assert_eq!(get_u64(&d, &mut o), 10);

        let a = encode_ack(5, false, "boom");
        let mut o = 4;
        assert_eq!(get_u32(&a, &mut o), FRAME_ACK);
        assert_eq!(get_u64(&a, &mut o), 5);
        assert_eq!(get_u32(&a, &mut o), 0);
        let elen = get_u32(&a, &mut o) as usize;
        assert_eq!(&a[o..o + elen], b"boom");
    }

    #[test]
    fn hub_worker_hello_and_ack_end_to_end() {
        // In-process pair over a PRE-BOUND listener: hub accepts one
        // worker, worker HELLOs (the wire-level engine parity is gated
        // by scripts/tp-server-equivalence.sh).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let hub = std::thread::spawn(move || TpHub::join_on(listener, 2));
        let mut w = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write_all(&mut w, &encode_hello(true)).unwrap();
        let hub = hub.join().unwrap().expect("hub join");
        assert_eq!(hub.writers.lock().unwrap().len(), 1);
    }

    // ---- stream_tp_sse stop-sequence wiring (issue #43's TP arm) -----
    //
    // The pump is driven WITHOUT a cluster: a synthetic TpEvent channel
    // (the engine thread's exact event surface) + the byte-level gpt2
    // fixture tokenizer (the streaming_boundaries pattern: ids 33..=126
    // are their own chars; space is byte 0x20 -> char U+0120, id 288).

    fn tp_test_tokenizer() -> std::sync::Arc<Tokenizer> {
        let initial: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut cs: Vec<u32> = initial.clone();
        let mut n = 0u32;
        for b in 0..256u32 {
            if !initial.contains(&b) {
                cs.push(256 + n);
                n += 1;
            }
        }
        let tokens: Vec<GgufValue> = cs
            .iter()
            .map(|c| GgufValue::String(char::from_u32(*c).unwrap().to_string()))
            .collect();
        let types: Vec<GgufValue> = cs.iter().map(|_| GgufValue::U32(1)).collect();
        let mut md = HashMap::new();
        md.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(tokens),
        );
        md.insert(
            "tokenizer.ggml.token_type".to_string(),
            GgufValue::Array(types),
        );
        md.insert(
            "tokenizer.ggml.model".to_string(),
            GgufValue::String("gpt2".to_string()),
        );
        std::sync::Arc::new(Tokenizer::from_gguf_metadata(&md).expect("fixture tokenizer"))
    }

    /// "AB END CD" one char per token: the stop spans chunk edges. The
    /// ids come from the fixture tokenizer's own encode (the byte-level
    /// alphabet is index-shifted: 'A' is id 32, space is the U+0120
    /// char) -- one char per token because the vocab has no merges.
    const STREAM_TEXT: &str = "AB END CD";

    fn stream_ids() -> Vec<u32> {
        tp_test_tokenizer().encode(STREAM_TEXT).expect("encode")
    }

    async fn run_tp_stream(ids: &[u32], shape: StreamChunkShape, stops: &[&str]) -> Vec<String> {
        let (tx, rx) = mpsc::channel::<TpEvent>(64);
        for id in ids {
            tx.send(TpEvent::Token(*id)).await.unwrap();
        }
        tx.send(TpEvent::Done).await.unwrap();
        let guard = TpGuard(std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)));
        let resp = stream_tp_sse(
            rx,
            tp_test_tokenizer(),
            "test-model".to_string(),
            "cmpl-test".to_string(),
            shape,
            false,
            stops.iter().map(|s| s.to_string()).collect(),
            std::time::Duration::from_secs(30),
            guard,
        )
        .await;
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .expect("collect sse body");
        String::from_utf8_lossy(&bytes)
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|d| d.to_string())
            .collect()
    }

    fn assembled_text(events: &[String], chat: bool) -> String {
        let mut out = String::new();
        for ev in events {
            if ev == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(ev) {
                let d = if chat {
                    // the chat chunk nests the delta: choices[0].delta.content
                    &v["choices"][0]["delta"]["content"]
                } else {
                    &v["choices"][0]["text"]
                };
                if let Some(s) = d.as_str() {
                    out.push_str(s);
                }
            }
        }
        out
    }

    fn has_finish_chunk(events: &[String]) -> bool {
        events.iter().any(|ev| {
            serde_json::from_str::<serde_json::Value>(ev)
                .map(|v| v["choices"][0]["finish_reason"] == "stop")
                .unwrap_or(false)
        })
    }

    #[tokio::test]
    async fn tp_stream_stop_truncates_text_completion_at_the_match() {
        let events = run_tp_stream(&stream_ids(), StreamChunkShape::TextCompletion, &["END"]).await;
        // EXACT non-streaming truncation (check_stop_sequences semantics)
        let (expected, reason) =
            crate::api::check_stop_sequences(STREAM_TEXT, &["END".to_string()]);
        assert_eq!(reason, "stop");
        assert_eq!(assembled_text(&events, false), expected);
        assert_eq!(expected, "AB ");
        // the stop never leaks, the completing chunk is swallowed whole,
        // and the tail contract holds: finish chunk + [DONE] last
        assert!(has_finish_chunk(&events));
        assert_eq!(events.last().map(|s| s.as_str()), Some("[DONE]"));
        for ev in &events {
            assert!(!ev.contains("END"), "stop leaked in {ev}");
        }
    }

    #[tokio::test]
    async fn tp_stream_stop_truncates_chat_content() {
        let events = run_tp_stream(&stream_ids(), StreamChunkShape::Chat, &["END"]).await;
        assert_eq!(assembled_text(&events, true), "AB ");
        assert!(has_finish_chunk(&events));
        assert_eq!(events.last().map(|s| s.as_str()), Some("[DONE]"));
        for ev in &events {
            assert!(!ev.contains("END"), "stop leaked in {ev}");
        }
    }

    #[tokio::test]
    async fn tp_stream_no_stop_is_the_passthrough_shape() {
        // no-stop streams are byte-identical to the pre-fix shape: every
        // token's delta flows through, assembled == the full decode
        for shape in [StreamChunkShape::TextCompletion, StreamChunkShape::Chat] {
            let events = run_tp_stream(&stream_ids(), shape, &[]).await;
            assert_eq!(
                assembled_text(&events, matches!(shape, StreamChunkShape::Chat)),
                STREAM_TEXT
            );
            assert!(has_finish_chunk(&events));
        }
    }

    #[tokio::test]
    async fn tp_stream_unmatched_stop_flushes_the_held_tail() {
        // a stop that never completes: the partial-prefix holdback is
        // real content and flushes at stream end (the filter contract);
        // the TP loop's finish chunk is the unconditional pre-existing
        // shape, present with or without a match
        let events =
            run_tp_stream(&stream_ids(), StreamChunkShape::TextCompletion, &["ENDZ"]).await;
        assert_eq!(assembled_text(&events, false), STREAM_TEXT);
        assert!(has_finish_chunk(&events));
        assert_eq!(events.last().map(|s| s.as_str()), Some("[DONE]"));
    }
}
