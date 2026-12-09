//! Async serving prefix-cache store (the 2026-12-08e recorded follow-up:
//! the post-prefill snapshot D2H + copies were engine-tick-blocking -- a
//! ~5% TTFT tax on short-prompt/no-reuse shapes, wikitext control +6%,
//! synthetic bench pp512 -5%).
//!
//! Design: at prefill completion the engine thread ENQUEUES per-layer
//! raw-pool-bits D2H copies (f32/f16/e4m3, matching the pool dtype --
//! raw f16 halves both the wire bytes and the DRAM entry for the
//! default f16 serving pool, losslessly: raw bits -> f32 -> RNE
//! re-encode is the identity) into a pinned host staging buffer on the
//! ENGINE's stream and records a completion event; the tick returns
//! immediately.  A dedicated snapshot thread waits on the event,
//! materialises `KvSnapshot`s and inserts into the `SharedPrefixCache`.
//! CONSISTENCY INVARIANT: the entry becomes probe-able only at that
//! insert -- an entry is never visible before its KV is fully resident
//! in DRAM.
//!
//! Lifetime: the D2H copies ride the engine stream, so any later engine
//! work that reuses the run's pool pages is ordered behind them.  A
//! staging slot is moved OUT of the ring into the in-flight job while
//! its copies drain (free = `buf.is_some()`), so neither the engine's
//! next store nor the snapshot thread can touch a live buffer, and no
//! lock is held across a blocking wait.  Backpressure: a small slot
//! ring bounds the pinned DRAM; when no slot is free the caller falls
//! back to the old SYNCHRONOUS store (the hit rate is kept; the tax is
//! bounded and rare).  TEMPURA_NO_ASYNC_PREFIX_STORE=1 bisects to the
//! sync path.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use tempura_engine::cutile_kv_cache::{CutileKvCache, KvDtype};
use tempura_engine::{KvSnapshot, SharedPrefixCache};

/// A pinned staging slot; `buf == None` means the buffer is checked out
/// by an in-flight job (the "busy" flag).
struct Slot {
    buf: Option<cuda_core::PinnedHostBuffer<u8>>,
    buf_bytes: usize,
}

struct Job {
    slot: usize,
    buf: cuda_core::PinnedHostBuffer<u8>,
    buf_bytes: usize,
    event: cuda_core::Event,
    prompt: Vec<u32>,
    salt: Option<String>,
    tokens: usize,
    kv_dim: usize,
    n_layers: usize,
    dtype: KvDtype,
}

struct Inner {
    slots: Mutex<Vec<Slot>>,
    table: SharedPrefixCache,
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

/// Pinned staging slots.  Two keeps a second prefill's store off the
/// critical path while the first is still draining; each slot grows
/// geometrically to the largest snapshot seen.
const N_SLOTS: usize = 2;
/// Single-slot ceiling: past this the sync path is used instead (a
/// 2048-token prompt at 256 KiB f32/token ~ 512 MiB -- realistic
/// serving shapes sit far below; the cap bounds worst-case pinned
/// DRAM).
const MAX_SLOT_BYTES: usize = 512 * 1024 * 1024;

impl PrefixSnapshotter {
    pub fn new(table: SharedPrefixCache) -> Self {
        let (tx, rx) = mpsc::channel::<Job>();
        let inner = Arc::new(Inner {
            slots: Mutex::new(Vec::new()),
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

    /// Enqueue an async store of `kv`'s live prefix `[0..prompt.len())`.
    /// Returns false when the snapshotter cannot take the job (no free
    /// slot, staging ceiling, enqueue error) -- the caller falls back
    /// to the synchronous store.  On success the entry is guaranteed to
    /// land in the table (or be refused by its budget) once the
    /// in-flight D2H completes; before that it is invisible to probes.
    pub fn try_enqueue(&self, kv: &CutileKvCache, prompt: &[u32], salt: Option<String>) -> bool {
        let tokens = prompt.len();
        if tokens == 0 || kv.seq_len() != tokens {
            return false; // decode already advanced past the prompt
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

        let (si, buf, buf_bytes, event) = {
            let stream = kv.snapshot_stream();
            let event = match stream.context().new_event() {
                Ok(e) => e,
                Err(_) => return false,
            };
            let mut slots = match self.inner.slots.lock() {
                Ok(s) => s,
                Err(_) => return false,
            };
            if slots.is_empty() {
                slots.extend((0..N_SLOTS).map(|_| Slot {
                    buf: None,
                    buf_bytes: 0,
                }));
            }
            let free = slots.iter().position(|s| s.buf.is_some());
            let Some(si) = free else {
                self.inner.exhausted.fetch_add(1, Ordering::Relaxed);
                return false;
            };
            let slot = &mut slots[si];
            if slot.buf_bytes < total {
                match cuda_core::PinnedHostBuffer::<u8>::zeroed(stream.context(), total) {
                    Ok(b) => {
                        slot.buf = Some(b);
                        slot.buf_bytes = total;
                    }
                    Err(_) => return false,
                }
            }
            let buf_bytes = slot.buf_bytes;
            let mut buf = slot.buf.take().expect("free slot holds a buffer");
            // Enqueue the raw D2H copies + completion event, then check
            // the slot OUT into the job.  On any failure the buffer goes
            // back and the caller takes the sync path.
            let ok = kv
                .enqueue_prefix_snapshot(tokens, buf.as_mut_ptr(), buf_bytes)
                .map(|tb| tb == tensor_bytes)
                .unwrap_or(false)
                && event.record(stream).is_ok();
            if !ok {
                slots[si].buf = Some(buf);
                return false;
            }
            (si, buf, buf_bytes, event)
        };
        let job = Job {
            slot: si,
            buf,
            buf_bytes,
            event,
            prompt: prompt.to_vec(),
            salt,
            tokens,
            kv_dim,
            n_layers,
            dtype,
        };
        match self.tx.as_ref().map(|tx| tx.send(job)) {
            Some(Ok(())) => {
                self.inner.enqueued.fetch_add(1, Ordering::Relaxed);
                true
            }
            // Snapshotter shutting down (or the worker died): the send
            // error hands the job back; re-slot its buffer and drop the
            // bytes (nothing waits on the pinned contents anymore).
            Some(Err(err)) => {
                let job = err.0;
                return_slot(&self.inner, job.slot, Some(job.buf), job.buf_bytes);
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
        // Dropping the sender closes the channel: the worker drains
        // every QUEUED job (each only waits on its own already-enqueued
        // copies) and exits on disconnect; join keeps the pinned
        // buffers alive across the last D2H -- freeing the model / KV
        // pool before these copies read them would be use-after-free.
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop(inner: Arc<Inner>, rx: mpsc::Receiver<Job>) {
    while let Ok(job) = rx.recv() {
        let Job {
            slot,
            buf,
            buf_bytes,
            event,
            prompt,
            salt,
            tokens,
            kv_dim,
            n_layers,
            dtype,
        } = job;
        // Wait for the D2H copies: blocks THIS thread, never the tick.
        if event.synchronize().is_err() {
            eprintln!("[engine] prefix-cache async store: event sync failed");
            return_slot(&inner, slot, Some(buf), buf_bytes);
            continue;
        }
        let bytes = buf.as_slice();
        let tensor_bytes = tokens * kv_dim
            * match dtype {
                KvDtype::F32 => 4,
                KvDtype::F16 => 2,
                KvDtype::E4M3 => 1,
            };
        let elems = tokens * kv_dim;
        let mut k_data = Vec::with_capacity(n_layers);
        let mut v_data = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let k_t = &bytes[l * 2 * tensor_bytes..(l * 2 + 1) * tensor_bytes];
            let v_t = &bytes[(l * 2 + 1) * tensor_bytes..(l * 2 + 2) * tensor_bytes];
            k_data.push(std::sync::Arc::new(snapshot_from_raw(k_t, elems, dtype)));
            v_data.push(std::sync::Arc::new(snapshot_from_raw(v_t, elems, dtype)));
        }
        // Only NOW does the entry become probe-able.
        if let Ok(mut table) = inner.table.lock() {
            table.store_kv_with_salt(&prompt, salt.as_deref(), k_data, v_data, tokens);
        }
        return_slot(&inner, slot, Some(buf), buf_bytes);
    }
}

fn return_slot(
    inner: &Inner,
    slot: usize,
    buf: Option<cuda_core::PinnedHostBuffer<u8>>,
    buf_bytes: usize,
) {
    if let Ok(mut slots) = inner.slots.lock() {
        if let Some(s) = slots.get_mut(slot) {
            if s.buf.is_none() {
                s.buf = buf;
            }
            if s.buf_bytes < buf_bytes {
                s.buf_bytes = buf_bytes;
            }
        }
    }
}

/// Reinterpret raw pool bits (`tokens * kv_dim` elements of the pool
/// dtype) as a `KvSnapshot`.  The to_vec copy is the one DRAM copy the
/// entry owns outright; the pinned slot goes back to the ring.
fn snapshot_from_raw(bytes: &[u8], elems: usize, dtype: KvDtype) -> KvSnapshot {
    match dtype {
        KvDtype::F32 => {
            let v: Vec<f32> = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const f32, elems).to_vec()
            };
            KvSnapshot::F32(v)
        }
        KvDtype::F16 => {
            let v: Vec<u16> = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const u16, elems).to_vec()
            };
            KvSnapshot::F16(v)
        }
        KvDtype::E4M3 => KvSnapshot::E4m3(bytes[..elems].to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_from_raw_f32() {
        let vals = vec![1.0f32, -2.5, 3.25];
        let bytes: Vec<u8> = vals.iter().flat_map(|f| f.to_le_bytes()).collect();
        match snapshot_from_raw(&bytes, 3, KvDtype::F32) {
            KvSnapshot::F32(v) => assert_eq!(v, vals),
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn snapshot_from_raw_f16() {
        let bits = vec![0x3c00u16, 0xc000];
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        match snapshot_from_raw(&bytes, 2, KvDtype::F16) {
            KvSnapshot::F16(v) => assert_eq!(v, bits),
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn snapshot_from_raw_e4m3() {
        let bytes = vec![0x38u8, 0xb8];
        match snapshot_from_raw(&bytes, 2, KvDtype::E4M3) {
            KvSnapshot::E4m3(v) => assert_eq!(v, bytes),
            _ => panic!("wrong variant"),
        }
    }
}
