//! Async serving prefix-cache store (the 2026-12-08e recorded follow-up:
//! the post-prefill snapshot D2H + host-side conversions taxed the
//! engine tick on no-reuse shapes -- wikitext control +6% TTFT,
//! synthetic bench pp512 -5%).
//!
//! Design (v2 -- the first cut enqueued the D2H itself on the engine
//! stream; TTFT includes exactly one decode step past prefill, and
//! that step SERIALIZED behind a ~100 MB same-stream transfer, so the
//! measured residual stayed.  The transfer is now DEVICE-STAGED):
//!
//! 1. At prefill completion the engine thread ENQUEUES per-layer
//!    raw-pool-bits D2D copies (f32/f16/e4m3, matching the pool dtype
//!    -- raw f16 halves both the wire bytes and the DRAM entry for the
//!    default f16 serving pool, losslessly: raw bits -> f32 -> RNE
//!    re-encode is the identity) into a snapshotter-owned DEVICE
//!    staging buffer on the ENGINE stream and records a completion
//!    event.  The tick only pays the D2D (~0.5-1 ms for a ~100 MB
//!    snapshot; the pool pages are pinned for exactly that long --
//!    later pool reuse is stream-ordered behind it -- and never by the
//!    D2H, which reads the STABLE staging copy).
//! 2. A dedicated snapshot thread waits on the event, then drains the
//!    staging copy with D2H enqueues on its OWN (created, hence
//!    non-legacy) copy stream -- no serialization with the engine
//!    stream -- landing the bytes straight into the final `KvSnapshot`
//!    vectors, and inserts into the `SharedPrefixCache`.
//!
//! CONSISTENCY INVARIANT: the entry becomes probe-able only at that
//! insert -- an entry is never visible before its KV is fully resident
//! in DRAM.
//!
//! Backpressure: a 2-slot staging ring bounds the device memory; when
//! no slot is free the caller falls back to the old SYNCHRONOUS store
//! (the hit rate is kept; the tax is bounded and rare).
//! TEMPURA_NO_ASYNC_PREFIX_STORE=1 bisects to the sync path.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use tempura_engine::cutile_kv_cache::{CutileKvCache, KvDtype};
use tempura_engine::{BlockSpec, KvSnapshot, SharedPrefixBlockTable};

/// Which table the snapshotter feeds: the full-prompt-hash table
/// (today's scheme) or the block-granular trie (#25).  The slot ring /
/// staging / worker machinery is shared -- only the insert differs.
#[derive(Clone)]
pub enum SnapshotTable {
    Full(tempura_engine::SharedPrefixCache),
    Block(SharedPrefixBlockTable),
}

#[derive(Clone)]
struct Slot {
    ptr: cuda_core::sys::CUdeviceptr,
    bytes: usize,
    busy: bool,
}

struct Job {
    slot: usize,
    ptr: cuda_core::sys::CUdeviceptr,
    event: cuda_core::Event,
    /// Full token ids of the stored run: the prompt (full arm) or the
    /// prompt + generated reply (block arm -- the chain walk's input).
    token_ids: Vec<u32>,
    salt: Option<String>,
    /// Snapshot span size (tokens): `token_ids.len() - start`.
    tokens: usize,
    /// Block arm: span start + the pre-planned block specs.  The full
    /// arm carries start = 0 and no specs.
    start: usize,
    specs: Vec<BlockSpec>,
    kv_dim: usize,
    n_layers: usize,
    dtype: KvDtype,
    copy_stream: Arc<cuda_core::Stream>,
}

struct Inner {
    slots: Mutex<Vec<Slot>>,
    /// Superseded staging allocations (slot growth); freed when the
    /// snapshotter drops, after the worker joined.
    retired: Mutex<Vec<cuda_core::sys::CUdeviceptr>>,
    /// The worker's copy stream (created lazily -- the context is only
    /// reachable from the first store's engine stream).
    copy_stream: Mutex<Option<Arc<cuda_core::Stream>>>,
    table: SnapshotTable,
    /// Diagnostic: jobs handed to the snapshot thread.
    enqueued: AtomicU64,
    /// Diagnostic: stores that found no free slot and took the sync
    /// fallback.
    exhausted: AtomicU64,
}

pub struct PrefixSnapshotter {
    tx: Option<mpsc::Sender<Job>>,
    inner: Arc<Inner>,
    handle: Option<std::thread::JoinHandle<()>>,
}

/// Device staging slots.  Two keep a second prefill's store off the
/// critical path while the first is still draining; each slot grows
/// geometrically to the largest snapshot seen.
const N_SLOTS: usize = 2;
/// Single-slot ceiling: past this the sync path is used instead (a
/// 2048-token prompt at 128 KiB f16/token = 256 MiB -- realistic
/// serving shapes sit far below; the cap bounds worst-case VRAM).
const MAX_SLOT_BYTES: usize = 256 * 1024 * 1024;

impl PrefixSnapshotter {
    pub fn new(table: SnapshotTable) -> Self {
        let (tx, rx) = mpsc::channel::<Job>();
        let inner = Arc::new(Inner {
            slots: Mutex::new(Vec::new()),
            retired: Mutex::new(Vec::new()),
            copy_stream: Mutex::new(None),
            table,
            enqueued: AtomicU64::new(0),
            exhausted: AtomicU64::new(0),
        });
        let worker = Arc::clone(&inner);
        let handle = std::thread::Builder::new()
            .name("prefix-store".into())
            .spawn(move || worker_loop(worker, rx))
            .expect("spawn prefix-store thread");
        Self {
            tx: Some(tx),
            inner,
            handle: Some(handle),
        }
    }

    /// Enqueue an async store of `kv`'s live prefix `[0..token_ids.len())`
    /// (the full-prompt arm).  Returns false when the snapshotter cannot
    /// take the job (no free slot, staging ceiling, enqueue error) -- the
    /// caller falls back to the synchronous store.  On success the entry
    /// is guaranteed to land in the table (or be refused by its budget)
    /// once the in-flight copy completes; before that it is invisible to
    /// probes.
    pub fn try_enqueue(&self, kv: &CutileKvCache, prompt: &[u32], salt: Option<String>) -> bool {
        self.try_enqueue_span(kv, prompt, 0, Vec::new(), salt)
    }

    /// Block arm: enqueue the span `[start .. token_ids.len())` of the
    /// completed run (prompt + reply), split per `specs` at insert.
    pub fn try_enqueue_blocks(
        &self,
        kv: &CutileKvCache,
        token_ids: &[u32],
        start: usize,
        specs: Vec<BlockSpec>,
        salt: Option<String>,
    ) -> bool {
        self.try_enqueue_span(kv, token_ids, start, specs, salt)
    }

    fn try_enqueue_span(
        &self,
        kv: &CutileKvCache,
        token_ids: &[u32],
        start: usize,
        specs: Vec<BlockSpec>,
        salt: Option<String>,
    ) -> bool {
        if start > token_ids.len() {
            return false;
        }
        let tokens = token_ids.len() - start;
        if tokens == 0 || kv.seq_len() != token_ids.len() {
            return false; // decode already advanced past the run
        }
        let kv_dim = kv.kv_dim();
        let n_layers = kv.n_layers();
        let dtype = kv.kv_dtype();
        let elem = match dtype {
            KvDtype::F32 => 4,
            KvDtype::F16 => 2,
            KvDtype::E4M3 => 1,
        };
        let tensor_bytes = match tokens.checked_mul(kv_dim) {
            Some(e) => e * elem,
            None => return false,
        };
        let total = match tensor_bytes.checked_mul(2 * n_layers.max(1)) {
            Some(t) if t != 0 && t <= MAX_SLOT_BYTES => t,
            _ => return false,
        };

        let stream = kv.snapshot_stream();
        let ctx = stream.context().clone();
        let event = match ctx.new_event() {
            Ok(e) => e,
            Err(_) => return false,
        };
        let mut slots = match self.inner.slots.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if slots.len() < N_SLOTS {
            slots.resize(
                N_SLOTS,
                Slot {
                    ptr: 0,
                    bytes: 0,
                    busy: false,
                },
            );
        }
        // The copy stream and slot growth are one-time; the sync
        // fallback absorbs any allocation failure.
        {
            let mut cs = match self.inner.copy_stream.lock() {
                Ok(cs) => cs,
                Err(_) => return false,
            };
            if cs.is_none() {
                match ctx.new_stream() {
                    Ok(s) => *cs = Some(s),
                    Err(_) => return false,
                }
            }
        }
        let Some(si) = slots.iter().position(|s| !s.busy) else {
            self.inner.exhausted.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if slots[si].bytes < total {
            let mut ptr = 0u64;
            unsafe {
                if cuda_core::sys::cuMemAllocAsync(
                    &mut ptr as *mut cuda_core::sys::CUdeviceptr,
                    total,
                    stream.cu_stream(),
                ) != 0
                {
                    return false;
                }
            }
            if ptr == 0 {
                return false;
            }
            // The superseded (smaller) buffer is only replaced on a
            // non-busy slot; it is retired for freeing at drop.
            if slots[si].ptr != 0 {
                if let Ok(mut retired) = self.inner.retired.lock() {
                    retired.push(slots[si].ptr);
                }
            }
            slots[si].ptr = ptr;
            slots[si].bytes = total;
        }
        let ptr = slots[si].ptr;
        // Enqueue the raw D2D copies + completion event, then check
        // the slot OUT into the job.  On any failure the slot stays
        // free and the caller takes the sync path (no enqueue reads
        // the slot afterwards: same-stream ordering makes the stale
        // copies harmless).
        let ok = kv
            .enqueue_prefix_snapshot_range(start, tokens, ptr, slots[si].bytes)
            .map(|tb| tb == tensor_bytes)
            .unwrap_or(false)
            && event.record(stream).is_ok();
        if !ok {
            return false;
        }
        let copy_stream = match self.inner.copy_stream.lock() {
            Ok(cs) => match cs.clone() {
                Some(s) => s,
                None => return false,
            },
            Err(_) => return false,
        };
        slots[si].busy = true;
        drop(slots);
        let job = Job {
            slot: si,
            ptr,
            event,
            token_ids: token_ids.to_vec(),
            salt,
            tokens,
            start,
            specs,
            kv_dim,
            n_layers,
            dtype,
            copy_stream,
        };
        match self.tx.as_ref().map(|tx| tx.send(job)) {
            Some(Ok(())) => {
                self.inner.enqueued.fetch_add(1, Ordering::Relaxed);
                true
            }
            // Snapshotter shutting down (or the worker died): the send
            // error hands the job back; nothing reads the staging
            // bytes (the worker is gone), so just re-free the slot.
            Some(Err(err)) => {
                let job = err.0;
                if let Ok(mut slots) = self.inner.slots.lock() {
                    if let Some(s) = slots.get_mut(job.slot) {
                        s.busy = false;
                    }
                }
                false
            }
            None => false,
        }
    }

    /// (enqueued, sync-fallback count) -- diagnostic surface.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.inner.enqueued.load(Ordering::Relaxed),
            self.inner.exhausted.load(Ordering::Relaxed),
        )
    }
}

impl Drop for PrefixSnapshotter {
    fn drop(&mut self) {
        // Final counters (the slot-exhaustion sweep's evidence line).
        let (enq, ex) = self.stats();
        eprintln!("[engine] prefix store shutting down: enqueued={enq} sync-fallback={ex}");
        // Dropping the sender closes the channel: the worker drains
        // every QUEUED job (each only waits on its own already-enqueued
        // copies) and exits on disconnect.  Join BEFORE freeing the
        // staging allocations -- a pending copy must never outlive its
        // buffer.
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let mut to_free: Vec<cuda_core::sys::CUdeviceptr> = Vec::new();
        if let Ok(retired) = self.inner.retired.lock() {
            to_free.extend(retired.iter().copied());
        }
        if let Ok(slots) = self.inner.slots.lock() {
            to_free.extend(slots.iter().map(|s| s.ptr).filter(|&p| p != 0));
        }
        for ptr in to_free {
            unsafe {
                let _ = cuda_core::sys::cuMemFreeAsync(ptr, std::ptr::null_mut());
            }
        }
    }
}

fn worker_loop(inner: Arc<Inner>, rx: mpsc::Receiver<Job>) {
    while let Ok(job) = rx.recv() {
        let Job {
            slot,
            ptr,
            event,
            token_ids,
            salt,
            tokens,
            start,
            specs,
            kv_dim,
            n_layers,
            dtype,
            copy_stream,
        } = job;
        // Wait for the engine-stream D2D staging copies: blocks THIS
        // thread, never the tick.
        if event.synchronize().is_err() {
            eprintln!("[engine] prefix-cache async store: event sync failed");
            if let Ok(mut slots) = inner.slots.lock() {
                if let Some(s) = slots.get_mut(slot) {
                    s.busy = false;
                }
            }
            continue;
        }
        // Bind the context (the raw memcpy below needs it current),
        // then drain the STABLE staging copy into the final snapshot
        // vectors: one async D2H per tensor queued on the worker's OWN
        // stream -- never the engine's -- then a single sync.
        let _ = copy_stream.context().bind_to_thread();
        let elems = tokens * kv_dim;
        let tensor_bytes = elems
            * match dtype {
                KvDtype::F32 => 4,
                KvDtype::F16 => 2,
                KvDtype::E4M3 => 1,
            };
        // Typed destination vectors: the D2H lands straight into the
        // buffer the KvSnapshot will own (zero extra host copies).
        // Each entry holds exactly one live vector.
        let mut scratch: Vec<(Vec<f32>, Vec<u16>, Vec<u8>)> = Vec::with_capacity(2 * n_layers);
        let mut enqueued = 0usize;
        for t in 0..2 * n_layers {
            let (host_ptr, bytes) = match dtype {
                KvDtype::F32 => {
                    let mut v = vec![0f32; elems];
                    let p = v.as_mut_ptr() as *mut u8;
                    scratch.push((v, Vec::new(), Vec::new()));
                    (p, elems * 4)
                }
                KvDtype::F16 => {
                    let mut v = vec![0u16; elems];
                    let p = v.as_mut_ptr() as *mut u8;
                    scratch.push((Vec::new(), v, Vec::new()));
                    (p, elems * 2)
                }
                KvDtype::E4M3 => {
                    let mut v = vec![0u8; elems];
                    let p = v.as_mut_ptr();
                    scratch.push((Vec::new(), Vec::new(), v));
                    (p, elems)
                }
            };
            unsafe {
                let rc = cuda_core::sys::cuMemcpyDtoHAsync_v2(
                    host_ptr as *mut _,
                    ptr + (t * tensor_bytes) as cuda_core::sys::CUdeviceptr,
                    bytes,
                    copy_stream.cu_stream(),
                );
                if rc != 0 {
                    eprintln!("[engine] prefix-cache async store: D2H rc={rc}");
                    break;
                }
            }
            enqueued += 1;
        }
        // A scratch vector whose D2H never landed (or is half-written)
        // simply disappears with the failed job.
        if enqueued == 2 * n_layers && copy_stream.synchronize().is_ok() {
            let mut it = scratch.into_iter();
            let mut take = || {
                let (f, h, b) = it.next().expect("scratch per tensor");
                match dtype {
                    KvDtype::F32 => KvSnapshot::F32(f),
                    KvDtype::F16 => KvSnapshot::F16(h),
                    KvDtype::E4M3 => KvSnapshot::E4m3(b),
                }
            };
            let mut k_data = Vec::with_capacity(n_layers);
            let mut v_data = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                k_data.push(std::sync::Arc::new(take()));
                v_data.push(std::sync::Arc::new(take()));
            }
            // Only NOW does the entry become probe-able.
            match &inner.table {
                SnapshotTable::Full(table) => {
                    if let Ok(mut table) = table.lock() {
                        table.store_kv_with_salt(
                            &token_ids,
                            salt.as_deref(),
                            k_data,
                            v_data,
                            tokens,
                        );
                    }
                }
                SnapshotTable::Block(table) => {
                    if let Ok(mut table) = table.lock() {
                        let kv_dims = vec![kv_dim; k_data.len()];
                        table.store_span(
                            &specs,
                            start,
                            &token_ids,
                            &kv_dims,
                            &k_data,
                            &v_data,
                        );
                    }
                }
            }
        }
        if let Ok(mut slots) = inner.slots.lock() {
            if let Some(s) = slots.get_mut(slot) {
                s.busy = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_slot_ring_sizes_are_bounded() {
        // Layout-adjacent constants: the staging ceiling keeps two
        // slots at >= a share of free VRAM on the 5090 (32 GB).
        assert_eq!(N_SLOTS, 2);
        assert!(MAX_SLOT_BYTES <= 256 * 1024 * 1024);
        assert!(MAX_SLOT_BYTES * N_SLOTS <= 512 * 1024 * 1024);
    }
}
