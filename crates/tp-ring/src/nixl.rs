//! The NIXL/UCX transport (feature `nixl`): registered DRAM buffers, one
//! agent per rank process (two when the successor and predecessor ride
//! DIFFERENT fabric devices — see [`NixlWire::bind`]), writes to the
//! successor + reverse ack writes to the predecessor, notifications as
//! arrival signals.
//!
//! Environment (GB10 recipe, round 21): `NIXL_PREFIX`, `LD_LIBRARY_PATH`,
//! `NIXL_PLUGIN_DIR` for the build/runtime. Device pinning (round 27):
//! `TEMPURA_RING_SUCC_DEV` / `TEMPURA_RING_PRED_DEV` name the mlx5
//! devices facing the two peers (per-agent `ucx_devices` backend param —
//! UCX multi-device NET_DEVICES lists do NOT resolve per-ep on the
//! point-to-point triangle; verified with raw ucx_perftest). `UCX_TLS`
//! stays UNSET (the nixl UCX plugin rejects explicit TLS without
//! cuda_copy when GPUs are visible).

use std::collections::VecDeque;

use nixl_sys::{
    Agent, MemType, MemoryRegion, NixlDescriptor, NotificationMap, OptArgs, RegistrationHandle,
    XferDescList, XferOp, XferRequest, XferStatus,
};

use crate::bootstrap::{self, RankEntry};
use crate::driver::{RingError, RingWire, SegmentDest};
use crate::schedule::{max_seg_elems, predecessor, successor, RingConfig};

/// Registered DRAM buffer of `T` (round-21 `DramBuf` pattern, generic).
/// One handle PER AGENT the buffer is reachable through (round 27: the
/// data buffer is registered on both link agents when the wire runs two).
#[derive(Debug)]
pub struct Dram<T: Copy> {
    pub v: Vec<T>,
    pub handles: Vec<RegistrationHandle>,
}

impl<T: Copy> Dram<T> {
    fn new(v: Vec<T>) -> Self {
        Dram { v, handles: Vec::new() }
    }
    pub fn addr(&self) -> u64 {
        self.v.as_ptr() as u64
    }
}

impl<T: Copy + Send + Sync + std::fmt::Debug> MemoryRegion for Dram<T> {
    unsafe fn as_ptr(&self) -> *const u8 {
        self.v.as_ptr() as *const u8
    }
    fn size(&self) -> usize {
        self.v.len() * std::mem::size_of::<T>()
    }
}

impl<T: Copy + Send + Sync + std::fmt::Debug> NixlDescriptor for Dram<T> {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }
    fn device_id(&self) -> u64 {
        0
    }
}

#[derive(Clone)]
struct Remote {
    name: String,
    data_addr: u64,
    stage_addr: u64,
    ack_addr: u64,
}

/// Ack-write pool: a completed ack write's slot cannot be reused for a new
/// value (the in-flight write would read the overwritten word and could
/// publish a LARGER consumed count than reality — that would license a slot
/// overwrite at the sender). Round-robin, completion-gated.
const ACK_SLOTS: usize = 16;

pub struct NixlWire {
    /// The link-SUCCESSOR agent (all data writes; the current process-wide
    /// agent on single-agent wires). Pinned via `ucx_devices` when
    /// TEMPURA_RING_SUCC_DEV names a device.
    pub agent: Agent,
    /// The link-PREDECESSOR agent (ack writes, arrivals; Some only when the
    /// succ/pred pins DIFFER — the N=3 triangle, where the two peers ride
    /// different mlx5 devices and UCX multi-device ep resolution cannot be
    /// trusted to pick the reachable one per ep).
    pred_agent: Option<Agent>,
    rank: u32,
    slots: usize,
    slot_elems: usize,
    pub data: Dram<f32>,
    stage: Dram<f32>,
    /// Written by the successor; read with a volatile load (RDMA landing).
    ack_word: Dram<u64>,
    /// Source words for my reverse ack writes.
    ack_pool: Dram<u64>,
    ack_reqs: Vec<Option<XferRequest>>,
    ack_cursor: usize,
    ack_last_posted: u64,
    succ: Remote,
    pred: Remote,
    data_reqs: VecDeque<XferRequest>,
    /// Parallel to `data_reqs`: the tag of each in-flight data write (the
    /// prof timeline keys completion events to tags).
    data_tags: VecDeque<u64>,
    /// Parallel to `data_reqs`: byte size, for the in-flight high-water
    /// marks (the round-24 concurrency measurement).
    data_sizes: VecDeque<usize>,
    inflight_bytes: usize,
    notifs: NotificationMap,
    arrivals: VecDeque<u64>,
}

/// SAFETY: the wire is owned by ONE thread at a time (the RingAllReduce
/// bridge serializes every collective behind its Mutex; the multi-process
/// gate/bench binaries are single-threaded). The NotificationMap's raw
/// NonNull is never touched concurrently. This mirrors the p24 NIXL
/// backend's Send discipline for the same vendored bindings.
unsafe impl Send for NixlWire {}

impl NixlWire {
    /// Build the agent(s) + UCX backend(s), allocate + register the
    /// buffers, run the bootstrap against `coord` (`host:port`), load the
    /// successor's and predecessor's metadata.
    ///
    /// PER-PEER DEVICE PINNING (round 27): `TEMPURA_RING_SUCC_DEV` /
    /// `TEMPURA_RING_PRED_DEV` name the mlx5 devices facing the successor
    /// and predecessor (e.g. both `mlx5_0` / `mlx5_1` on the N=3 GB10
    /// triangle for the ring order 9b99->a772->d33b). Each agent's UCX
    /// context is then restricted to ONE device via nixl's `ucx_devices`
    /// backend param — ep resolution is deterministic (the round-24
    /// "Destination is unreachable" trap: UCX multi-device selection
    /// picks a device that has no physical link to the peer and the ep
    /// hangs; verified with raw ucx_perftest on the triangle, both
    /// list orders). Equal/unset pins keep the single-agent wire.
    pub fn bind(cfg: &RingConfig, coord: &str) -> Result<Self, RingError> {
        cfg.validate();
        let slot_elems = max_seg_elems(cfg);
        assert!(slot_elems >= 1, "empty stage slots");

        let succ_dev = std::env::var("TEMPURA_RING_SUCC_DEV").ok().filter(|s| !s.is_empty());
        let pred_dev = std::env::var("TEMPURA_RING_PRED_DEV").ok().filter(|s| !s.is_empty());
        let two_agents = succ_dev.is_some() && succ_dev != pred_dev;

        // The pin mechanism: UCX_NET_DEVICES per agent creation. Each
        // Agent's create_backend runs its own ucp_init, which re-reads the
        // env — so setenv immediately before each backend creation pins
        // that context (the VERIFIED mechanism: a pinned context's md is
        // ~400 bytes vs ~970 unpinned; nixl's `device_list` backend param
        // (-> ucp_config_modify NET_DEVICES) does NOT restrict — mdsize
        // diagnostic, round 27). The nixl GPU/TLS gotcha does not apply
        // (UCX_TLS stays unset).
        let make_agent = |name: &str, dev: Option<&str>| -> Result<Agent, RingError> {
            match dev {
                Some(d) => std::env::set_var("UCX_NET_DEVICES", format!("{d}:1")),
                None => std::env::remove_var("UCX_NET_DEVICES"),
            }
            let agent = Agent::new(name).map_err(|e| RingError(format!("agent create: {e:?}")))?;
            let (_mems, mut params) = agent
                .get_plugin_params("UCX")
                .map_err(|e| RingError(format!("ucx params: {e:?}")))?;
            if let Some(d) = dev {
                // Belt and braces: the plugin's device_list param (a
                // no-op on nixl 1.5.2, kept for forward compatibility).
                params
                    .set("device_list", d)
                    .map_err(|e| RingError(format!("set device_list: {e:?}")))?;
            }
            agent
                .create_backend("UCX", &params)
                .map_err(|e| RingError(format!("ucx backend: {e:?}")))?;
            Ok(agent)
        };

        let pid = std::process::id();
        // Save/restore the ambient UCX_NET_DEVICES around agent creation.
        let saved_und = std::env::var("UCX_NET_DEVICES").ok();
        let agent = make_agent(&format!("tp-ring-s{}-{}", cfg.rank, pid), succ_dev.as_deref())?;
        let pred_agent = if two_agents {
            Some(make_agent(
                &format!("tp-ring-p{}-{}", cfg.rank, pid),
                pred_dev.as_deref(),
            )?)
        } else {
            None
        };
        match saved_und {
            Some(v) => std::env::set_var("UCX_NET_DEVICES", v),
            None => std::env::remove_var("UCX_NET_DEVICES"),
        }
        // The agent that owns the predecessor-facing link (ack writes,
        // stage/data receives). On single-agent wires this is `agent`.
        let pagent = pred_agent.as_ref().unwrap_or(&agent);

        fn reg<T: Copy + Send + Sync + std::fmt::Debug>(
            agent: &Agent,
            name: &str,
            d: &mut Dram<T>,
        ) -> Result<(), RingError> {
            let h = agent
                .register_memory(&*d, None)
                .map_err(|e| RingError(format!("register {name}: {e:?}")))?;
            d.handles.push(h);
            Ok(())
        }
        let mut data = Dram::new(vec![0f32; cfg.elems]);
        let mut stage = Dram::new(vec![0f32; cfg.slots * slot_elems]);
        let mut ack_word = Dram::new(vec![0u64; 1]);
        let mut ack_pool = Dram::new(vec![0u64; ACK_SLOTS]);
        // Buffer ownership per link: data is the SOURCE of my writes to
        // the successor (link-S registration) AND the TARGET of the
        // predecessor's allgather writes (link-P registration). stage
        // receives the predecessor's reduce-scatter (link-P). ack_word is
        // written by the successor's reverse acks (link-S). ack_pool is
        // the source of MY ack writes to the predecessor (link-P).
        reg(&agent, "data:succ", &mut data)?;
        if two_agents {
            reg(pagent, "data:pred", &mut data)?;
        }
        reg(pagent, "stage", &mut stage)?;
        reg(&agent, "ack_word", &mut ack_word)?;
        reg(pagent, "ack_pool", &mut ack_pool)?;

        let md = agent
            .get_local_md()
            .map_err(|e| RingError(format!("local md: {e:?}")))?;
        let md_p = if two_agents {
            pagent
                .get_local_md()
                .map_err(|e| RingError(format!("local md p: {e:?}")))?
        } else {
            md.clone()
        };
        let mine = RankEntry {
            rank: cfg.rank,
            world: cfg.world,
            elems: cfg.elems as u64,
            seg_elems: cfg.seg_elems as u32,
            slots: cfg.slots as u32,
            md,
            md_p,
            data_addr: data.addr(),
            stage_addr: stage.addr(),
            ack_addr: ack_word.addr(),
            a2a_stage_fwd_addr: 0,
            a2a_stage_rev_addr: 0,
            ack_a2a_fwd_addr: 0,
            ack_a2a_rev_addr: 0,
        };
        let entries =
            bootstrap::client(coord, &mine).map_err(|e| RingError(format!("bootstrap: {e}")))?;
        if entries.len() != cfg.world as usize {
            return Err(RingError(format!(
                "bootstrap returned {} entries for world {}",
                entries.len(),
                cfg.world
            )));
        }

        // Remote md pairing: my link-S agent writes the SUCCESSOR's
        // stage/data, which live on the successor's link-P agent — so it
        // loads `succ.md_p`. My link-P agent writes the PREDECESSOR's
        // ack_word, which lives on the predecessor's link-S agent — so it
        // loads `pred.md`.
        let load = |agent: &Agent, e: &RankEntry, md: &[u8]| -> Result<Remote, RingError> {
            Ok(Remote {
                name: agent
                    .load_remote_md(md)
                    .map_err(|err| RingError(format!("load remote md rank {}: {err:?}", e.rank)))?,
                data_addr: e.data_addr,
                stage_addr: e.stage_addr,
                ack_addr: e.ack_addr,
            })
        };
        // The coordinator broadcasts entries in ARRIVAL order — look up by
        // rank field, never by index.
        let find = |r: u32| -> Result<&RankEntry, RingError> {
            entries
                .iter()
                .find(|e| e.rank == r)
                .ok_or_else(|| RingError(format!("bootstrap missing rank {}", r)))
        };
        let succ_e = find(successor(cfg.rank, cfg.world))?;
        let pred_e = find(predecessor(cfg.rank, cfg.world))?;
        let succ = load(&agent, succ_e, &succ_e.md_p)?;
        let pred = if pred_e.rank == succ_e.rank {
            succ.clone()
        } else {
            load(pagent, pred_e, &pred_e.md)?
        };

        Ok(NixlWire {
            agent,
            pred_agent,
            rank: cfg.rank,
            slots: cfg.slots,
            slot_elems,
            data,
            stage,
            ack_word,
            ack_pool,
            ack_reqs: (0..ACK_SLOTS).map(|_| None).collect(),
            ack_cursor: 0,
            ack_last_posted: 0,
            succ,
            pred,
            data_reqs: VecDeque::new(),
            data_tags: VecDeque::new(),
            data_sizes: VecDeque::new(),
            inflight_bytes: 0,
            notifs: NotificationMap::new().map_err(|e| RingError(format!("notif map: {e:?}")))?,
            arrivals: VecDeque::new(),
        })
    }

    /// Track an in-flight data write + the concurrency high-water marks
    /// (round 24's single-stream-hypothesis measurement).
    fn push_data_req(&mut self, req: XferRequest, tag: u64, bytes: usize) {
        self.data_reqs.push_back(req);
        self.data_tags.push_back(tag);
        self.data_sizes.push_back(bytes);
        self.inflight_bytes += bytes;
        crate::prof::max(crate::prof::MAX_INFLIGHT_POSTS, self.data_reqs.len() as u64);
        crate::prof::max(crate::prof::MAX_INFLIGHT_BYTES, self.inflight_bytes as u64);
    }

    fn dlist(addr: u64, len: usize) -> Result<XferDescList<'static>, RingError> {
        let mut l =
            XferDescList::new(MemType::Dram).map_err(|e| RingError(format!("dlist: {e:?}")))?;
        l.add_desc(addr as usize, len, 0);
        Ok(l)
    }

    /// Drain the notification map into the persistent arrivals queue
    /// (tags parse exactly as [`RingWire::poll_arrival`] does). Shared by
    /// poll_arrival and flush_grace — the round-26 serving bug: the
    /// original flush_grace DISCARDED drained notifications, so a notif
    /// that arrived while the peer sat in its post-forward flush (rank 0
    /// already posting the NEXT forward's segments) was dropped on the
    /// floor and the peer's next collective waited for it forever.
    fn drain_notifs_into_arrivals(&mut self) -> Result<(), RingError> {
        {
            let _g = crate::prof::time(crate::prof::GET_NOTIFS);
            // Both agents: the predecessor's data-write notifications land
            // on the link-P agent, but the link-S agent's worker must be
            // progressed too (its AMs, handshakes) — the notif map is keyed
            // by agent name, so one shared map serves both.
            self.agent
                .get_notifications(&mut self.notifs, None)
                .map_err(|e| RingError(format!("get notifs: {e:?}")))?;
            if let Some(pa) = &self.pred_agent {
                pa.get_notifications(&mut self.notifs, None)
                    .map_err(|e| RingError(format!("get notifs p: {e:?}")))?;
            }
        }
        let _g = crate::prof::time(crate::prof::TAKE_NOTIFS);
        let drained = self
            .notifs
            .take_notifs()
            .map_err(|e| RingError(format!("take notifs: {e:?}")))?;
        drop(_g);
        for (_agent, msgs) in drained {
            for m in msgs {
                if let Some(t) = m.strip_prefix("R#") {
                    let (lo, hi) = match t.split_once('-') {
                        Some((a, b)) => (
                            a.parse::<u64>().map_err(|_| {
                                RingError(format!(
                                    "rank {}: malformed tag notification {:?}",
                                    self.rank, m
                                ))
                            })?,
                            b.parse::<u64>().map_err(|_| {
                                RingError(format!(
                                    "rank {}: malformed tag notification {:?}",
                                    self.rank, m
                                ))
                            })?,
                        ),
                        None => {
                            let n = t.parse::<u64>().map_err(|_| {
                                RingError(format!(
                                    "rank {}: malformed tag notification {:?}",
                                    self.rank, m
                                ))
                            })?;
                            (n, n)
                        }
                    };
                    crate::prof::tag_notif_seen(hi);
                    for tag in lo..=hi {
                        self.arrivals.push_back(tag);
                    }
                }
                // everything else is a nixl/UCX internal notification
                // (handshakes etc.) — not ours, skip it
            }
        }
        Ok(())
    }

    /// Drive UCX worker progress, bounded by a grace period. Round 26
    /// serving semantics: progress until NOTHING is in flight (every
    /// posted write completed AND its notification AM had a progress
    /// pass — the notif AMs are flushed by THIS side's worker), or the
    /// deadline. The original round-22 fabric bug: exiting right after
    /// the last collective can drop a pending notif and deadlock the
    /// peer; the serving shape (a worker blocking on its control socket
    /// between forwards, with nobody else progressing this agent) makes
    /// that drop PERMANENT — found by the concurrent-request server
    /// gate, 2026-12-09. `ms == 0` still performs one full pass.
    fn flush_grace_inner(&mut self, ms: u64) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(ms);
        // Require one FULL pass with nothing in flight AFTER the drain:
        // the final write's completion (during poll_completion) releases
        // its notification AM, which then needs one more progress pass to
        // actually go out.
        let mut clean_pass = false;
        loop {
            if let Err(e) = self.drain_notifs_into_arrivals() {
                eprintln!("flush_grace: {e}");
                return;
            }
            let _ = self.poll_completion();
            // Drain completed ack writes too: an in-flight ack at forward
            // end would stall the peer's slot backpressure with nobody
            // progressing this agent (the same serving-shape hazard).
            let pagent = self.pred_agent.as_ref().unwrap_or(&self.agent);
            for r in self.ack_reqs.iter_mut() {
                if let Some(req) = r {
                    if let Ok(st) = pagent.get_xfer_status(req) {
                        if st == XferStatus::Success {
                            *r = None;
                        }
                    }
                }
            }
            let acks_busy = self.ack_reqs.iter().any(|r| r.is_some());
            if self.data_reqs.is_empty() && !acks_busy {
                if clean_pass {
                    return;
                }
                clean_pass = true;
                continue;
            }
            clean_pass = false;
            if std::time::Instant::now() >= deadline {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

impl RingWire for NixlWire {
    fn post_segment(
        &mut self,
        elo: usize,
        ehi: usize,
        dest: SegmentDest,
        tag: u64,
    ) -> Result<(), RingError> {
        use crate::prof;
        let _g_create = prof::time(prof::XFER_CREATE);
        let len_bytes = (ehi - elo) * 4;
        let local = Self::dlist(self.data.addr() + (elo * 4) as u64, len_bytes)?;
        let (remote_base, remote_off) = match dest {
            SegmentDest::StageSlot(slot) => {
                (self.succ.stage_addr, (slot * self.slot_elems * 4) as u64)
            }
            SegmentDest::DataAt(e) => (self.succ.data_addr, (e * 4) as u64),
        };
        let remote = Self::dlist(remote_base + remote_off, len_bytes)?;
        let mut args = OptArgs::new().map_err(|e| RingError(format!("optargs: {e:?}")))?;
        args.set_has_notification(true)
            .map_err(|e| RingError(format!("set notif flag: {e:?}")))?;
        // The vendored map's drain API (`take_notifs`) is UTF-8-only, so the
        // tag rides as a prefixed decimal string; nixl/UCX also delivers
        // its own internal (binary/handshake) notifications, which the
        // "R#" prefix lets us skip.
        args.set_notification_message(format!("R#{tag}").as_bytes())
            .map_err(|e| RingError(format!("set notif msg: {e:?}")))?;
        let req = self
            .agent
            .create_xfer_req(XferOp::Write, &local, &remote, &self.succ.name, Some(&args))
            .map_err(|e| RingError(format!("rank {}: create xfer: {e:?}", self.rank)))?;
        drop(_g_create);
        let _g_post = prof::time(prof::XFER_POST);
        self.agent
            .post_xfer_req(&req, None)
            .map_err(|e| RingError(format!("rank {}: post xfer: {e:?}", self.rank)))?;
        drop(_g_post);
        prof::tag_posted(tag);
        self.push_data_req(req, tag, len_bytes);
        Ok(())
    }

    /// Round 24 merged write: a driver run (consecutive segments of one
    /// step, contiguous locally and at the receiver — RS runs stay within
    /// one slot-ring revolution, AG runs within one chunk) becomes ONE
    /// NIXL Write with ONE notification covering the whole tag range.
    /// Byte-identical to per-segment posts by the driver's contiguity
    /// rules; only WHEN bytes move changes, never the reduction order.
    fn post_batch(
        &mut self,
        segs: &[(crate::schedule::Seg, SegmentDest)],
        first_tag: u64,
    ) -> Result<(), RingError> {
        if segs.is_empty() {
            return Ok(());
        }
        use crate::prof;
        let _g_create = prof::time(prof::XFER_CREATE);
        let elo = segs[0].0.elo;
        let ehi = segs[segs.len() - 1].0.ehi;
        // Contiguity contract (driver-guaranteed; verified here because a
        // violation would silently corrupt the peer's stage buffer):
        // consecutive segs share local range endpoints + step, and RS dests
        // are consecutive slots (AG dests are implied by elo).
        for w in segs.windows(2) {
            if w[0].0.ehi != w[1].0.elo || w[0].0.step != w[1].0.step {
                return Err(RingError(format!(
                    "rank {}: non-contiguous run ({}..{} then {}..{}, steps {} {})",
                    self.rank,
                    w[0].0.elo,
                    w[0].0.ehi,
                    w[1].0.elo,
                    w[1].0.ehi,
                    w[0].0.step,
                    w[1].0.step
                )));
            }
            match (w[0].1, w[1].1) {
                (SegmentDest::StageSlot(a), SegmentDest::StageSlot(b)) => {
                    if b != a + 1 {
                        return Err(RingError(format!(
                            "rank {}: RS run slot jump {} -> {}",
                            self.rank, a, b
                        )));
                    }
                }
                (SegmentDest::DataAt(_), SegmentDest::DataAt(_)) => {}
                _ => return Err(RingError(format!("rank {}: mixed run dests", self.rank))),
            }
        }
        let len_bytes = (ehi - elo) * 4;
        let (remote_base, remote_off) = match segs[0].1 {
            SegmentDest::StageSlot(slot) => {
                (self.succ.stage_addr, (slot * self.slot_elems * 4) as u64)
            }
            SegmentDest::DataAt(e) => (self.succ.data_addr, (e * 4) as u64),
        };
        let local = Self::dlist(self.data.addr() + (elo * 4) as u64, len_bytes)?;
        let remote = Self::dlist(remote_base + remote_off, len_bytes)?;
        let mut args = OptArgs::new().map_err(|e| RingError(format!("optargs: {e:?}")))?;
        args.set_has_notification(true)
            .map_err(|e| RingError(format!("set notif flag: {e:?}")))?;
        // Range notification "R#<lo>-<hi>": the single write's completion
        // places ALL the run's bytes, so every covered tag is deliverable —
        // one notification AM instead of one per segment (round 24).
        args.set_notification_message(
            format!("R#{first_tag}-{}", first_tag + segs.len() as u64 - 1).as_bytes(),
        )
        .map_err(|e| RingError(format!("set notif msg: {e:?}")))?;
        let req = self
            .agent
            .create_xfer_req(XferOp::Write, &local, &remote, &self.succ.name, Some(&args))
            .map_err(|e| RingError(format!("rank {}: create xfer: {e:?}", self.rank)))?;
        drop(_g_create);
        let _g_post = prof::time(prof::XFER_POST);
        self.agent
            .post_xfer_req(&req, None)
            .map_err(|e| RingError(format!("rank {}: post xfer: {e:?}", self.rank)))?;
        drop(_g_post);
        prof::tag_posted(first_tag);
        self.push_data_req(req, first_tag, len_bytes);
        Ok(())
    }

    fn post_ack(&mut self, value: u64) -> Result<(), RingError> {
        if value == self.ack_last_posted {
            return Ok(());
        }
        for _ in 0..ACK_SLOTS {
            let slot = self.ack_cursor % ACK_SLOTS;
            self.ack_cursor += 1;
            let free = match &self.ack_reqs[slot] {
                None => true,
                Some(r) => {
                    let pagent = self.pred_agent.as_ref().unwrap_or(&self.agent);
                    let st = pagent
                        .get_xfer_status(r)
                        .map_err(|e| RingError(format!("ack status: {e:?}")))?;
                    if st == XferStatus::Success {
                        self.ack_reqs[slot] = None;
                        true
                    } else {
                        false
                    }
                }
            };
            if !free {
                continue;
            }
            self.ack_pool.v[slot] = value;
            let _g = crate::prof::time(crate::prof::ACK_POST);
            // The link-P agent owns ack writes (the predecessor-facing ep).
            let pagent = self.pred_agent.as_ref().unwrap_or(&self.agent);
            let local = Self::dlist(self.ack_pool.addr() + (slot * 8) as u64, 8)?;
            let remote = Self::dlist(self.pred.ack_addr, 8)?;
            let req = pagent
                .create_xfer_req(XferOp::Write, &local, &remote, &self.pred.name, None)
                .map_err(|e| RingError(format!("rank {}: ack create: {e:?}", self.rank)))?;
            pagent
                .post_xfer_req(&req, None)
                .map_err(|e| RingError(format!("rank {}: ack post: {e:?}", self.rank)))?;
            self.ack_reqs[slot] = Some(req);
            self.ack_last_posted = value;
            return Ok(());
        }
        // All ack slots busy: defer; the driver loop retries every iteration.
        Ok(())
    }

    fn ack_value(&self) -> u64 {
        // Volatile: the successor's reverse write lands here via UCX.
        unsafe { std::ptr::read_volatile(&self.ack_word.v[0]) }
    }

    fn poll_completion(&mut self) -> Result<bool, RingError> {
        use crate::prof;
        let mut drained = false;
        let mut i = 0;
        while i < self.data_reqs.len() {
            let _g = prof::time(prof::XFER_STATUS);
            let st = self
                .agent
                .get_xfer_status(&self.data_reqs[i])
                .map_err(|e| RingError(format!("xfer status: {e:?}")))?;
            drop(_g);
            if st == XferStatus::Success {
                self.data_reqs.remove(i);
                prof::tag_completed(self.data_tags.remove(i).unwrap_or(u64::MAX));
                if let Some(b) = self.data_sizes.remove(i) {
                    self.inflight_bytes = self.inflight_bytes.saturating_sub(b);
                }
                drained = true;
            } else {
                i += 1;
            }
        }
        Ok(drained)
    }

    fn outstanding(&self) -> usize {
        self.data_reqs.len()
    }

    fn poll_arrival(&mut self) -> Result<Option<u64>, RingError> {
        if self.arrivals.is_empty() {
            // Fill the C map, then DRAIN+clear it — re-reading without
            // draining would re-deliver old notifications forever.
            self.drain_notifs_into_arrivals()?;
        }
        Ok(self.arrivals.pop_front())
    }

    fn reduce_stage_into_data(
        &mut self,
        elo: usize,
        ehi: usize,
        slot: usize,
    ) -> Result<(), RingError> {
        let _g = crate::prof::time(crate::prof::REDUCE_FOLD);
        let len = ehi - elo;
        let base = slot * self.slot_elems;
        // Zip form: auto-vectorizes. The indexed form ran at ~0.4 GB/s
        // (scalar + bounds checks) and, at 16 MiB collectives, the fold sat
        // on the serialized ack chain as the dominant stage — round 24.
        let (d, s) = (&mut self.data.v, &self.stage.v);
        for (dst, src) in d[elo..ehi].iter_mut().zip(s[base..base + len].iter()) {
            *dst += *src;
        }
        Ok(())
    }

    fn copy_stage_into_data(
        &mut self,
        elo: usize,
        ehi: usize,
        slot: usize,
    ) -> Result<(), RingError> {
        let len = ehi - elo;
        let base = slot * self.slot_elems;
        let (d, st) = (&mut self.data.v, &self.stage.v);
        d[elo..ehi].copy_from_slice(&st[base..base + len]);
        Ok(())
    }

    fn fill_input(&mut self, f: &dyn Fn(u32, usize) -> f32) -> Result<(), RingError> {
        for (i, x) in self.data.v.iter_mut().enumerate() {
            *x = f(self.rank, i);
        }
        Ok(())
    }

    fn write_data_at(&mut self, lo: usize, src: &[f32]) -> Result<(), RingError> {
        let hi = lo + src.len();
        if hi > self.data.v.len() {
            return Err(RingError(format!(
                "write_data_at: {} elems at {} exceed the {}-elem buffer",
                src.len(),
                lo,
                self.data.v.len()
            )));
        }
        self.data.v[lo..hi].copy_from_slice(src);
        Ok(())
    }

    fn snapshot_data(&self) -> Result<Vec<f32>, RingError> {
        Ok(self.data.v.clone())
    }

    fn copy_in(&mut self, src: &[f32]) -> Result<(), RingError> {
        let _g = crate::prof::time(crate::prof::COPY_IN);
        // Prefix semantics: the wire is registered at the MAX shape; a
        // given collective may run at a smaller per-call elems.
        if src.len() > self.data.v.len() {
            return Err(RingError(format!(
                "copy_in: {} elems into a {}-elem wire",
                src.len(),
                self.data.v.len()
            )));
        }
        self.data.v[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn copy_out(&self, dst: &mut [f32]) -> Result<(), RingError> {
        let _g = crate::prof::time(crate::prof::COPY_OUT);
        if self.data.v.len() < dst.len() {
            return Err(RingError(format!(
                "copy_out: {} elems out of a {}-elem wire",
                dst.len(),
                self.data.v.len()
            )));
        }
        dst.copy_from_slice(&self.data.v[..dst.len()]);
        Ok(())
    }

    fn flush_grace(&mut self, ms: u64) -> Result<(), RingError> {
        // Delegate to the inherent method (UCX notification flush).
        NixlWire::flush_grace_inner(self, ms);
        Ok(())
    }
}

/// Round-24 transport-ceiling probe (the `putbw` subcommand): rank 0 posts
/// `iters` back-to-back whole-buffer Writes into the successor's data
/// buffer (notification ONLY on the last), then waits for completions;
/// rank 1 waits for the final notification and verifies the pattern. This
/// measures the raw nixl/UCX put path the ring rides on — single-stream
/// vs pipelined is controlled by `iters` in flight (all posted before any
/// completion wait, so `iters` > 1 IS concurrency).
/// The `--bidi` rest-arg makes BOTH ranks send simultaneously (the ring's
/// traffic shape: every rank sends and receives over the same ep pair).
impl NixlWire {
    /// Diagnostic helper (the `mdsize` subcommand): create one agent with
    /// the current TEMPURA_RING_SUCC_DEV pin and hand it back for md
    /// inspection — an unrestricted context packs addresses for ALL mlx5
    /// devices, a ucx_devices-pinned context only its one.
    pub fn diag_agent(name: &str) -> Result<Agent, RingError> {
        let dev = std::env::var("TEMPURA_RING_SUCC_DEV").ok().filter(|s| !s.is_empty());
        let agent = Agent::new(name).map_err(|e| RingError(format!("agent create: {e:?}")))?;
        let (_mems, mut params) = agent
            .get_plugin_params("UCX")
            .map_err(|e| RingError(format!("ucx params: {e:?}")))?;
        if let Some(d) = dev {
            params
                .set("ucx_devices", d.as_str())
                .map_err(|e| RingError(format!("set device_list: {e:?}")))?;
        }
        agent
            .create_backend("UCX", &params)
            .map_err(|e| RingError(format!("ucx backend: {e:?}")))?;
        Ok(agent)
    }

    pub fn putbw_sender(&mut self, iters: usize) -> Result<(), RingError> {
        let bytes = self.data.v.len() * 4;
        // deterministic pattern in my buffer
        for i in 0..self.data.v.len() {
            self.data.v[i] = crate::schedule::prng_f32(0xBEEF, 0, i);
        }
        let mut reqs = VecDeque::new();
        let t0 = std::time::Instant::now();
        for k in 0..iters {
            let local = Self::dlist(self.data.addr(), bytes)?;
            let remote = Self::dlist(self.succ.data_addr, bytes)?;
            let mut args = OptArgs::new().map_err(|e| RingError(format!("optargs: {e:?}")))?;
            if k + 1 == iters {
                args.set_has_notification(true)
                    .map_err(|e| RingError(format!("set notif flag: {e:?}")))?;
                args.set_notification_message(&b"R#PUTBW_DONE"[..])
                    .map_err(|e| RingError(format!("set notif msg: {e:?}")))?;
            }
            let req = self
                .agent
                .create_xfer_req(XferOp::Write, &local, &remote, &self.succ.name, Some(&args))
                .map_err(|e| RingError(format!("putbw create: {e:?}")))?;
            self.agent
                .post_xfer_req(&req, None)
                .map_err(|e| RingError(format!("putbw post: {e:?}")))?;
            reqs.push_back(req);
        }
        let posted = t0.elapsed();
        // wait for ALL completions
        while !reqs.is_empty() {
            let mut i = 0;
            while i < reqs.len() {
                let st = self
                    .agent
                    .get_xfer_status(&reqs[i])
                    .map_err(|e| RingError(format!("putbw status: {e:?}")))?;
                if st == XferStatus::Success {
                    reqs.remove(i);
                } else {
                    i += 1;
                }
            }
            std::hint::spin_loop();
        }
        let dt = t0.elapsed().as_secs_f64();
        let total = (bytes as u64 * iters as u64) as f64;
        println!(
            "PUTBW_SEND bytes={bytes} iters={iters} post_ms={:.3} total_s={:.6} gb_s={:.3} post_gb_s={:.3}",
            posted.as_secs_f64() * 1e3,
            dt,
            total / dt / 1e9,
            total / posted.as_secs_f64() / 1e9,
        );
        Ok(())
    }

    /// Bidirectional variant: BOTH ranks send `iters` whole-buffer writes to
    /// their successor while also receiving — the ring's exact traffic
    /// shape (every ep carries both directions). Bandwidth only: the
    /// buffers are simultaneously source and destination, so no pattern
    /// verification.
    pub fn putbw_bidi(&mut self, iters: usize) -> Result<(), RingError> {
        let bytes = self.data.v.len() * 4;
        for i in 0..self.data.v.len() {
            self.data.v[i] = crate::schedule::prng_f32(0xBEEF, self.rank, i);
        }
        let mut reqs = VecDeque::new();
        let t0 = std::time::Instant::now();
        for k in 0..iters {
            let local = Self::dlist(self.data.addr(), bytes)?;
            let remote = Self::dlist(self.succ.data_addr, bytes)?;
            let mut args = OptArgs::new().map_err(|e| RingError(format!("optargs: {e:?}")))?;
            if k + 1 == iters {
                args.set_has_notification(true)
                    .map_err(|e| RingError(format!("set notif flag: {e:?}")))?;
                args.set_notification_message(&b"R#PUTBW_DONE"[..])
                    .map_err(|e| RingError(format!("set notif msg: {e:?}")))?;
            }
            let req = self
                .agent
                .create_xfer_req(XferOp::Write, &local, &remote, &self.succ.name, Some(&args))
                .map_err(|e| RingError(format!("putbw create: {e:?}")))?;
            self.agent
                .post_xfer_req(&req, None)
                .map_err(|e| RingError(format!("putbw post: {e:?}")))?;
            reqs.push_back(req);
        }
        let mut notif_done = false;
        while !reqs.is_empty() || !notif_done {
            let mut i = 0;
            while i < reqs.len() {
                let st = self
                    .agent
                    .get_xfer_status(&reqs[i])
                    .map_err(|e| RingError(format!("putbw status: {e:?}")))?;
                if st == XferStatus::Success {
                    reqs.remove(i);
                } else {
                    i += 1;
                }
            }
            if !notif_done {
                self.agent
                    .get_notifications(&mut self.notifs, None)
                    .map_err(|e| RingError(format!("get notifs: {e:?}")))?;
                let drained = self
                    .notifs
                    .take_notifs()
                    .map_err(|e| RingError(format!("take notifs: {e:?}")))?;
                for (_a, msgs) in drained {
                    for m in msgs {
                        if m.contains("PUTBW_DONE") {
                            notif_done = true;
                        }
                    }
                }
            }
            std::hint::spin_loop();
        }
        let dt = t0.elapsed().as_secs_f64();
        let total = (bytes as u64 * iters as u64) as f64;
        println!(
            "PUTBW_BIDI rank={} bytes={bytes} iters={iters} total_s={:.6} gb_s={:.3}",
            self.rank,
            dt,
            total / dt / 1e9,
        );
        Ok(())
    }

    pub fn putbw_receiver(&mut self) -> Result<(), RingError> {
        let t0 = std::time::Instant::now();
        loop {
            self.agent
                .get_notifications(&mut self.notifs, None)
                .map_err(|e| RingError(format!("get notifs: {e:?}")))?;
            if let Some(pa) = &self.pred_agent {
                pa.get_notifications(&mut self.notifs, None)
                    .map_err(|e| RingError(format!("get notifs p: {e:?}")))?;
            }
            let drained = self
                .notifs
                .take_notifs()
                .map_err(|e| RingError(format!("take notifs: {e:?}")))?;
            let mut done = false;
            for (_a, msgs) in drained {
                for m in msgs {
                    if m.contains("PUTBW_DONE") {
                        done = true;
                    }
                }
            }
            if done {
                break;
            }
            if t0.elapsed().as_secs() > 120 {
                return Err(RingError("putbw receiver timeout".into()));
            }
            std::hint::spin_loop();
        }
        // verify the pattern landed
        let mut bad = 0usize;
        for i in 0..self.data.v.len() {
            let want = crate::schedule::prng_f32(0xBEEF, 0, i);
            if self.data.v[i].to_bits() != want.to_bits() {
                bad += 1;
            }
        }
        println!(
            "PUTBW_RECV ok={} elems={} first_notif_s={:.6}",
            bad == 0,
            self.data.v.len(),
            t0.elapsed().as_secs_f64()
        );
        if bad > 0 {
            return Err(RingError(format!("putbw pattern mismatch: {bad} elems")));
        }
        Ok(())
    }
}
