//! In-process `RingWire` (threads + channels) — the no-NIXL gate for the
//! FULL driver logic (schedule, gating, reordering, backpressure counters).
//! Transport-level hazards (RDMA slot overwrite) are exercised by the nixl
//! runs; here the semantics are: post = synchronous copy + tagged arrival
//! notification, ack = direct store.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use crate::driver::{RingError, RingWire, SegmentDest};

struct Peer {
    data: Mutex<Vec<f32>>,
    stage: Mutex<Vec<f32>>,
    ack: AtomicU64,
    tx: Mutex<mpsc::Sender<u64>>,
    rx: Mutex<mpsc::Receiver<u64>>,
}

/// Shared world of `world` ranks; `wire(rank)` hands out the per-rank
/// transport. All lock acquisitions are non-nested.
pub struct MemWorld {
    peers: Vec<Arc<Peer>>,
    slot_elems: usize,
    slots: usize,
}

impl MemWorld {
    pub fn new(world: usize, elems: usize, slot_elems: usize, slots: usize) -> Self {
        assert!(world >= 1);
        let peers: Vec<Arc<Peer>> = (0..world)
            .map(|_| {
                let (tx, rx) = mpsc::channel();
                Arc::new(Peer {
                    data: Mutex::new(vec![0f32; elems]),
                    stage: Mutex::new(vec![0f32; slots * slot_elems]),
                    ack: AtomicU64::new(0),
                    tx: Mutex::new(tx),
                    rx: Mutex::new(rx),
                })
            })
            .collect();
        MemWorld {
            peers,
            slot_elems,
            slots,
        }
    }

    pub fn wire(&self, rank: u32) -> MemWire {
        let n = self.peers.len();
        assert!((rank as usize) < n);
        MemWire {
            rank,
            slots: self.slots,
            slot_elems: self.slot_elems,
            me: self.peers[rank as usize].clone(),
            succ: self.peers[(rank as usize + 1) % n].clone(),
            pred: self.peers[(rank as usize + n - 1) % n].clone(),
            outstanding: 0,
        }
    }

    pub fn world(&self) -> u32 {
        self.peers.len() as u32
    }
}

pub struct MemWire {
    rank: u32,
    slots: usize,
    slot_elems: usize,
    me: Arc<Peer>,
    succ: Arc<Peer>,
    pred: Arc<Peer>,
    outstanding: usize,
}

impl RingWire for MemWire {
    fn post_segment(
        &mut self,
        elo: usize,
        ehi: usize,
        dest: SegmentDest,
        tag: u64,
    ) -> Result<(), RingError> {
        let len = ehi - elo;
        let payload = {
            let d = self.me.data.lock().unwrap();
            d[elo..ehi].to_vec()
        };
        match dest {
            SegmentDest::StageSlot(slot) => {
                let mut st = self.succ.stage.lock().unwrap();
                st[slot * self.slot_elems..slot * self.slot_elems + len].copy_from_slice(&payload);
            }
            SegmentDest::DataAt(off) => {
                let mut d = self.succ.data.lock().unwrap();
                d[off..off + len].copy_from_slice(&payload);
            }
        }
        self.succ.tx.lock().unwrap().send(tag).unwrap();
        self.outstanding += 1;
        Ok(())
    }

    fn post_ack(&mut self, value: u64) -> Result<(), RingError> {
        self.pred.ack.store(value, Ordering::SeqCst);
        Ok(())
    }

    fn ack_value(&self) -> u64 {
        self.me.ack.load(Ordering::SeqCst)
    }

    fn poll_completion(&mut self) -> Result<bool, RingError> {
        if self.outstanding > 0 {
            self.outstanding -= 1;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn outstanding(&self) -> usize {
        self.outstanding
    }

    fn poll_arrival(&mut self) -> Result<Option<u64>, RingError> {
        Ok(self.me.rx.lock().unwrap().try_recv().ok())
    }

    fn reduce_stage_into_data(
        &mut self,
        elo: usize,
        ehi: usize,
        slot: usize,
    ) -> Result<(), RingError> {
        let len = ehi - elo;
        let add = {
            let st = self.me.stage.lock().unwrap();
            st[slot * self.slot_elems..slot * self.slot_elems + len].to_vec()
        };
        let mut d = self.me.data.lock().unwrap();
        for k in 0..len {
            d[elo + k] += add[k];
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
        let src = {
            let st = self.me.stage.lock().unwrap();
            st[slot * self.slot_elems..slot * self.slot_elems + len].to_vec()
        };
        let mut d = self.me.data.lock().unwrap();
        d[elo..ehi].copy_from_slice(&src);
        Ok(())
    }

    fn fill_input(&mut self, f: &dyn Fn(u32, usize) -> f32) -> Result<(), RingError> {
        let mut d = self.me.data.lock().unwrap();
        for (i, x) in d.iter_mut().enumerate() {
            *x = f(self.rank, i);
        }
        Ok(())
    }

    fn write_data_at(&mut self, lo: usize, src: &[f32]) -> Result<(), RingError> {
        let mut d = self.me.data.lock().unwrap();
        if lo + src.len() > d.len() {
            return Err(RingError(format!(
                "write_data_at: {} elems at {} exceed the {}-elem buffer",
                src.len(),
                lo,
                d.len()
            )));
        }
        d[lo..lo + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn snapshot_data(&self) -> Result<Vec<f32>, RingError> {
        Ok(self.me.data.lock().unwrap().clone())
    }

    fn copy_in(&mut self, src: &[f32]) -> Result<(), RingError> {
        // Prefix semantics: the wire may be sized for a MAX shape while a
        // given collective runs at a smaller per-call elems (the AllReduce
        // bridge re-chunks per call).
        let mut d = self.me.data.lock().unwrap();
        if src.len() > d.len() {
            return Err(RingError(format!(
                "copy_in: {} elems into a {}-elem wire",
                src.len(),
                d.len()
            )));
        }
        d[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn copy_out(&self, dst: &mut [f32]) -> Result<(), RingError> {
        let d = self.me.data.lock().unwrap();
        if d.len() < dst.len() {
            return Err(RingError(format!(
                "copy_out: {} elems out of a {}-elem wire",
                dst.len(),
                d.len()
            )));
        }
        dst.copy_from_slice(&d[..dst.len()]);
        Ok(())
    }
}
