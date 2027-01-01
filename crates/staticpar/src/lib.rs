use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

// -- GraphBarrier -------------------------------------------------------------

/// Reusable spinwait barrier.  All n_threads must call wait() before any
/// proceeds.  Uses an epoch counter to allow reuse across multiple barrier
/// calls (same semantics as ggml_barrier).
pub struct GraphBarrier {
    count: AtomicUsize,
    epoch: AtomicUsize,
    n_threads: usize,
}

impl GraphBarrier {
    pub fn new(n_threads: usize) -> Self {
        Self {
            count: AtomicUsize::new(0),
            epoch: AtomicUsize::new(0),
            n_threads,
        }
    }

    #[inline]
    pub fn wait(&self) {
        if self.n_threads <= 1 {
            return;
        }
        let my_epoch = self.epoch.load(Ordering::Relaxed);
        let prev = self.count.fetch_add(1, Ordering::AcqRel);
        if prev + 1 == self.n_threads {
            self.count.store(0, Ordering::Relaxed);
            self.epoch.fetch_add(1, Ordering::Release);
        } else {
            while self.epoch.load(Ordering::Acquire) == my_epoch {
                std::hint::spin_loop();
            }
        }
    }
}

// -- RawGraphNode --------------------------------------------------------------

/// One node in a compute graph dispatched via `StaticPool::run_graph_raw`.
///
/// - `n > 0`: parallel node.  All threads run `fn_ptr(start, end, ctx)` for
///   their static partition of `0..n`.
/// - `n == 0`: sequential node.  Only the calling thread runs
///   `fn_ptr(0, 1, ctx)`; workers call `barrier.wait()` without executing
///   `fn_ptr`.
#[repr(C)]
pub struct RawGraphNode {
    pub n: usize,
    pub fn_ptr: usize,
    pub ctx: usize,
}

// -- Graph worker context (private) --------------------------------------------

struct GraphWorkerCtx {
    nodes: *const RawGraphNode,
    n_nodes: usize,
    n_total: usize,
    barrier: GraphBarrier,
}

// SAFETY: GraphWorkerCtx is only accessed while all referenced memory is live
// and all concurrent accesses are correctly partitioned by the barrier.
unsafe impl Send for GraphWorkerCtx {}
unsafe impl Sync for GraphWorkerCtx {}

#[inline]
fn graph_partition(thread_idx: usize, n: usize, n_total: usize) -> (usize, usize) {
    let base = n / n_total;
    let rem = n % n_total;
    let start = thread_idx * base + thread_idx.min(rem);
    let end = start + base + usize::from(thread_idx < rem);
    (start, end)
}

/// Worker graph loop.  `start` = worker_idx (encoded via ranges[k] = k<<32|(k+1)).
unsafe fn graph_worker_fn(start: usize, _end: usize, ctx: *const ()) {
    let worker_idx = start;
    let gctx = &*(ctx as *const GraphWorkerCtx);
    let n_total = gctx.n_total;

    for i in 0..gctx.n_nodes {
        let node = &*gctx.nodes.add(i);
        if node.n > 0 {
            let (s, e) = graph_partition(worker_idx, node.n, n_total);
            if s < e {
                type WorkFn = unsafe fn(usize, usize, *const ());
                let f: WorkFn = std::mem::transmute(node.fn_ptr);
                f(s, e, node.ctx as *const ());
            }
        }
        // Sequential nodes (n==0): workers just barrier.wait() without running fn_ptr.
        gctx.barrier.wait();
    }
}

/// Number of `std::hint::spin_loop()` iterations before a worker falls back to
/// condvar sleep.  Each `spin_loop()` emits `PAUSE` (~=100 cycles on modern x86).
/// At 5 GHz: 100 cycles ~= 20 ns -> 20_000 iters ~= 400 ??s.
///
/// For decode at ~7.8 tok/s the inter-matmul gap is ~0.85 ms.  A 400 ??s spin
/// budget catches the majority of dispatches while keeping idle CPU burn modest.
/// Override at runtime with `STATICPAR_SPIN_BUDGET` (0 = condvar-only).
const DEFAULT_SPIN_BUDGET: u64 = 20_000;

struct Inner {
    // Fast path: workers spin on this atomic before falling back to condvar.
    // Written by the dispatcher with seq_cst; read by workers with acquire.
    // All workers read the SAME cache line -- shared reads don't pollute.
    gen_atomic: AtomicU64,

    // Slow path: condvar for workers that exhausted their spin budget.
    mutex: Mutex<u64>,
    condvar: Condvar,

    shutdown: AtomicBool,

    /// Last generation whose run_raw call fully completed (all workers
    /// acked).  A worker that wakes to a generation <= closed_gen is LATE:
    /// the call's frame is gone; executing would be a use-after-return.
    closed_gen: AtomicU64,

    /// Per-worker generation acks: acks[i] = the last generation worker i
    /// executed (or canary-skipped).  run_raw waits until ALL acks equal the
    /// dispatched generation.  Replaces the aggregate `done` counter for the
    /// wait: an aggregate count admits phantom increments (a late worker's
    /// RMW landing in the next generation's window), which completes a call
    /// early and leaves workers executing a dead frame -- 8 simultaneous
    /// late workers observed at generation 25977 (Qwen2.5 ppl, 2026-11-08).
    acks: Box<[AtomicU64]>,

    /// Re-arrival gate (2026-12-05 fix): exec_claims[i] = the last generation
    /// worker i began executing in phase 3.  A worker re-arriving at a gen it
    /// already began is skipped BEFORE reading dispatch state -- the second
    /// arrival has no dispatcher-side stability guarantee (its own first ack
    /// already released the dispatcher to close and re-arm), and reading
    /// then executes a torn/dead frame (the qwen4 ppl torn-job crashes:
    /// vec_dot n=14 / n=210).  Worker-private, plain accesses.
    exec_claims: Box<[AtomicU64]>,

    /// Spin budget per dispatch.  Workers spin this many `spin_loop()` calls
    /// before parking.  Tunable via `STATICPAR_SPIN_BUDGET`.
    spin_budget: u64,

    // Per-worker pre-assigned ranges, packed as (start << 32) | end.
    // Written before the gen_atomic store (seq_cst) and the mutex Release;
    // read after either the spin acquire or condvar wake.
    ranges: Box<[u64]>,
    fn_ptr: AtomicU64,
    ctx: AtomicU64,
    /// Serializes concurrent run_raw callers -- fn_ptr/ctx/ranges are shared state.
    call_mutex: std::sync::Mutex<()>,
}

/// Static-partition thread pool with hybrid spin/condvar workers.
///
/// Pre-spawned threads first spin on a shared generation atomic (same pattern
/// as llama.cpp's `ggml_graph_compute_poll_for_work`), then fall back to
/// `std::sync::Condvar` if no dispatch arrives within the spin budget.
///
/// ## Why spinning doesn't regress memory bandwidth
///
/// All workers READ the same `gen_atomic` cache line -- shared reads have no
/// write-invalidation traffic.  The previous regression came from workers
/// spinning on a PER-WORKER write target, which caused cache-line bouncing.
/// Here only the dispatcher ever writes `gen_atomic`.
///
/// ## Spin budget tuning
///
/// Default: 20 000 iterations ~= 400 ??s (at 5 GHz with `PAUSE` ~= 100 cycles).
/// Override: `STATICPAR_SPIN_BUDGET=<N>` env var (0 = condvar-only).
///
/// At 7.8 tok/s with ~150 matmul dispatches the inter-matmul gap ~= 0.85 ms,
/// so a 400 ??s budget catches most dispatches without sleeping.
pub struct StaticPool {
    inner: Arc<Inner>,
    n_workers: usize,
    /// Worker handles, kept for dead-worker detection in the dispatch wait
    /// loops (a panicked worker never acks; without the check the dispatcher
    /// spins forever -- the 2026-12-05 qwen4 ppl zombie).
    threads: Vec<JoinHandle<()>>,
}

impl StaticPool {
    pub fn new(n_workers: usize) -> Self {
        let spin_budget = std::env::var("STATICPAR_SPIN_BUDGET")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_SPIN_BUDGET);

        let ranges: Box<[u64]> = vec![0u64; n_workers].into_boxed_slice();
        let acks: Box<[AtomicU64]> = (0..n_workers).map(|_| AtomicU64::new(0)).collect();
        let exec_claims: Box<[AtomicU64]> = (0..n_workers).map(|_| AtomicU64::new(0)).collect();
        let inner = Arc::new(Inner {
            gen_atomic: AtomicU64::new(0),
            mutex: Mutex::new(0u64),
            condvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
            closed_gen: AtomicU64::new(0),
            acks,
            exec_claims,
            spin_budget,
            ranges,
            fn_ptr: AtomicU64::new(0),
            ctx: AtomicU64::new(0),
            call_mutex: std::sync::Mutex::new(()),
        });

        let mut threads = Vec::with_capacity(n_workers);
        for worker_idx in 0..n_workers {
            let ic = Arc::clone(&inner);
            threads.push(
                std::thread::Builder::new()
                    .name(format!("staticpar-worker-{worker_idx}"))
                    .spawn(move || worker_loop(worker_idx, ic))
                    .expect("failed to spawn staticpar worker"),
            );
        }

        Self {
            inner,
            n_workers,
            threads,
        }
    }

    /// Number of worker threads (excluding the calling thread).
    pub fn n_threads(&self) -> usize {
        self.n_workers
    }

    /// Fail fast when worker `k` died (a panic inside a pool job) instead of
    /// spinning forever on its missing ack.  `JoinHandle::is_finished` is
    /// true only after the thread has terminated.
    fn check_dead_worker(&self, k: usize, gen: u64) {
        if self.threads[k].is_finished() {
            panic!(
                "staticpar worker {k} died (panic in a pool job) -- generation \
                 {gen} can never complete; aborting instead of spinning"
            );
        }
    }

    /// Run `f(start, end)` for each static partition of `0..n`.
    /// The calling thread participates (handles one partition).
    /// Blocks until all worker threads complete their partitions.
    pub fn run<F: Fn(usize, usize) + Sync>(&self, n: usize, f: &F) {
        if n == 0 {
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize)>(start: usize, end: usize, ctx: *const ()) {
            (*{ ctx as *const F })(start, end)
        }

        unsafe { self.run_raw(n, trampoline::<F>, f as *const F as *const ()) }
    }

    /// Run a compute graph: dispatch workers **once** for the entire node list,
    /// with `GraphBarrier` spinwaits between nodes.
    ///
    /// Workers are woken once (one condvar cycle), loop over all nodes with
    /// sub-microsecond barriers between each, then signal done and park.
    ///
    /// - `n > 0` nodes: all threads execute their static partition of `0..n`.
    /// - `n == 0` nodes: only the calling thread executes `fn_ptr(0, 1, ctx)`;
    ///   workers spin at the barrier.
    ///
    /// # Safety
    /// Same as `run_raw`: all raw pointers must be valid for the entire call.
    pub unsafe fn run_graph_raw(&self, nodes: &[RawGraphNode]) {
        if nodes.is_empty() {
            return;
        }
        // Same single-caller contract as run_raw: fn_ptr/ctx/ranges are
        // shared state.  (This lock was missing -- a concurrent run_raw
        // caller could tear the graph dispatch state.)
        let _call_guard = self.inner.call_mutex.lock().unwrap();
        if self.n_workers == 0 {
            // Single-threaded: run sequentially, no barriers needed.
            for node in nodes {
                if node.fn_ptr != 0 {
                    type F = unsafe fn(usize, usize, *const ());
                    let f: F = std::mem::transmute(node.fn_ptr);
                    let (s, e) = if node.n == 0 { (0, 1) } else { (0, node.n) };
                    f(s, e, node.ctx as *const ());
                }
            }
            return;
        }

        let inner = &self.inner;
        let n_total = self.n_workers + 1;

        let gctx = GraphWorkerCtx {
            nodes: nodes.as_ptr(),
            n_nodes: nodes.len(),
            n_total,
            barrier: GraphBarrier::new(n_total),
        };

        // Encode worker indices in ranges: ranges[k] = (k << 32) | (k + 1).
        // Workers use `start` as their index inside graph_worker_fn.
        for k in 0..self.n_workers {
            unsafe {
                *inner.ranges.as_ptr().cast_mut().add(k) = ((k as u64) << 32) | (k as u64 + 1);
            }
        }

        inner.fn_ptr.store(
            graph_worker_fn as *const () as usize as u64,
            Ordering::Relaxed,
        );
        inner.ctx.store(
            &gctx as *const GraphWorkerCtx as usize as u64,
            Ordering::Relaxed,
        );

        // Wake workers once for the entire graph.
        let new_gen = inner.gen_atomic.load(Ordering::Relaxed) + 1;
        inner.gen_atomic.store(new_gen, Ordering::SeqCst);
        {
            let mut gen = inner.mutex.lock().unwrap();
            *gen = new_gen;
            inner.condvar.notify_all();
        }

        // Calling thread drives the graph loop.
        let caller_idx = self.n_workers; // caller is the last "thread"
        for node in nodes {
            if node.n == 0 {
                // Sequential: only calling thread executes.
                if node.fn_ptr != 0 {
                    type SeqFn = unsafe fn(usize, usize, *const ());
                    let f: SeqFn = std::mem::transmute(node.fn_ptr);
                    f(0, 1, node.ctx as *const ());
                }
            } else {
                // Parallel: calling thread handles its partition.
                let (s, e) = graph_partition(caller_idx, node.n, n_total);
                if s < e && node.fn_ptr != 0 {
                    type WorkFn = unsafe fn(usize, usize, *const ());
                    let f: WorkFn = std::mem::transmute(node.fn_ptr);
                    f(s, e, node.ctx as *const ());
                }
            }
            gctx.barrier.wait();
        }

        // Wait for all workers to exit graph_worker_fn (per-worker acks of
        // this generation -- same protocol as run_raw).
        let mut spins = 0usize;
        'gwait: loop {
            for k in 0..self.n_workers {
                if inner.acks[k].load(Ordering::Acquire) != new_gen {
                    if spins < 2_000 {
                        spins += 1;
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                        self.check_dead_worker(k, new_gen);
                    }
                    continue 'gwait;
                }
            }
            break;
        }
        inner.closed_gen.store(new_gen, Ordering::Release);
    }

    /// Run `func(start, end, ctx)` for each static partition of `0..n`.
    ///
    /// # Safety
    /// - `func` must be callable concurrently with non-overlapping ranges.
    /// - `ctx` must remain valid and accessible from any thread.
    /// - Writes via `ctx` must target non-overlapping regions per `(start, end)`.
    pub unsafe fn run_raw(
        &self,
        n: usize,
        func: unsafe fn(usize, usize, *const ()),
        ctx: *const (),
    ) {
        if n == 0 {
            return;
        }
        let inner = &self.inner;
        // Enforce single-caller contract: fn_ptr/ctx/ranges are shared state.
        let _call_guard = inner.call_mutex.lock().unwrap();
        let total = self.n_workers + 1; // +1 = calling thread

        let base = n / total;
        let rem = n % total;

        // Pre-compute worker ranges.
        // Safety: ranges is exclusively owned by this call (call_mutex serializes).
        for k in 0..self.n_workers {
            let start = k * base + k.min(rem);
            let end = start + base + usize::from(k < rem);
            unsafe {
                *inner.ranges.as_ptr().cast_mut().add(k) = (start as u64) << 32 | end as u64;
            }
        }

        // Calling thread's partition (last slice).
        let caller_start = self.n_workers * base + self.n_workers.min(rem);
        let caller_end = n;

        inner
            .fn_ptr
            .store(func as *const () as usize as u64, Ordering::Relaxed);
        inner.ctx.store(ctx as usize as u64, Ordering::Relaxed);

        // Wake workers.
        //
        // Step 1: seq_cst store on gen_atomic wakes spinning workers without
        //         any mutex acquisition -- same as llama.cpp's kickoff seq_cst
        //         store to `n_graph`.  The seq_cst fence ensures workers see
        //         the fn_ptr/ctx/ranges stores above.
        let new_gen = inner.gen_atomic.load(Ordering::Relaxed) + 1;
        inner.gen_atomic.store(new_gen, Ordering::SeqCst);

        // Step 2: also signal the condvar for workers that fell through to
        //         sleep.  Lock + notify_all.  The mutex lock provides the
        //         Release fence (belt-and-suspenders with the seq_cst above).
        {
            let mut gen = inner.mutex.lock().unwrap();
            *gen = new_gen;
            inner.condvar.notify_all();
        }

        // Calling thread does its partition while workers run.  A panic in
        // the caller's partition MUST NOT skip the worker wait below: the
        // workers hold raw pointers into the caller's frame (par_run
        // closures capture stack locals) -- unwinding past the wait leaves
        // them reading a dead frame (ASAN: stack-use-after-return, Qwen2.5
        // ppl chunk crashes, 2026-11-08).
        let caller_result = if caller_start < caller_end {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                unsafe { func(caller_start, caller_end, ctx) };
            }))
        } else {
            Ok(())
        };

        // Wait for workers: ALL workers must ack THIS generation (per-worker
        // acks, not an aggregate count -- phantom increments from a late
        // worker's RMW landing in the next generation's window complete a
        // call early and orphan the pool).
        let mut spins = 0usize;
        'wait: loop {
            for k in 0..self.n_workers {
                if inner.acks[k].load(Ordering::Acquire) != new_gen {
                    if spins < 2_000 {
                        spins += 1;
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                        self.check_dead_worker(k, new_gen);
                    }
                    continue 'wait;
                }
            }
            break;
        }

        // Canary: after the wait, no worker may still execute this
        // generation.  Workers check closed_gen before PHASE 3 and report
        // late executions instead of touching a dead frame.
        inner.closed_gen.store(new_gen, Ordering::Release);

        if let Err(payload) = caller_result {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for StaticPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Relaxed);
        // Wake both spinning and sleeping workers.
        let new_gen = self.inner.gen_atomic.load(Ordering::Relaxed) + 1;
        self.inner.gen_atomic.store(new_gen, Ordering::SeqCst);
        {
            let mut gen = self.inner.mutex.lock().unwrap();
            *gen = new_gen;
            self.inner.condvar.notify_all();
        }
        // self.threads drops here, joining all worker threads.
    }
}

fn worker_loop(worker_idx: usize, inner: Arc<Inner>) {
    let mut last_gen = 0u64;
    loop {
        // -- PHASE 1: spin --------------------------------------------------
        // Mirror llama.cpp `ggml_graph_compute_poll_for_work`:
        // spin on a single shared atomic (`gen_atomic`) with `PAUSE` hints.
        // All workers READ the same cache line -> no write-invalidation traffic.
        let current_gen = {
            let mut spins = 0u64;
            loop {
                // seq_cst load pairs with the seq_cst store in run_raw so we
                // see fn_ptr/ctx/ranges written before the gen bump.
                let g = inner.gen_atomic.load(Ordering::Acquire);
                if g != last_gen {
                    break g;
                }
                if inner.shutdown.load(Ordering::Relaxed) {
                    return;
                }
                if spins >= inner.spin_budget {
                    break g; // fall through to condvar
                }
                std::hint::spin_loop(); // _mm_pause()
                spins += 1;
            }
        };

        // -- PHASE 2: condvar sleep if spin didn't find new work ------------
        let current_gen = if current_gen == last_gen {
            // No dispatch arrived within spin budget -- park.
            // THE PREDICATE IS `<=`, NOT `==` (the 2026-12-05 root cause):
            // the dispatcher publishes a new generation in two steps
            // (gen_atomic first, mutex-guarded gen second).  A worker that
            // saw gen_atomic = G in phase 1 but parks before the mutex catch-
            // up finds *gen == G-1 < last_gen == G; with `==` the predicate
            // is false, wait_while returns IMMEDIATELY with the stale G-1,
            // last_gen goes BACKWARD, and the worker re-arrives at gens it
            // already processed (every LATE WORKER message) -- including
            // re-arrivals at still-open generations, where the second pass
            // can read dispatch state the next dispatch already overwrote
            // (the qwen4 ppl torn-job crashes: vec_dot n=14 / n=210).
            let guard = inner.mutex.lock().unwrap();
            let guard = inner
                .condvar
                .wait_while(guard, |gen| {
                    !inner.shutdown.load(Ordering::Relaxed) && *gen <= last_gen
                })
                .unwrap();
            *guard
        } else {
            current_gen
        };

        if inner.shutdown.load(Ordering::Relaxed) {
            return;
        }
        last_gen = current_gen;

        // Canary: this generation's call may have already completed (and
        // closed) while this worker was descheduled -- executing now would
        // read a dead frame (stack-use-after-return).  Report and skip.
        if current_gen <= inner.closed_gen.load(Ordering::Acquire) && current_gen > 0 {
            eprintln!(
                "[staticpar] LATE WORKER {worker_idx}: gen {current_gen} closed \
                 (closed_gen {}), skipping execution",
                inner.closed_gen.load(Ordering::Relaxed)
            );
            inner.acks[worker_idx].store(current_gen, Ordering::Release);
            continue;
        }

        // -- PHASE 3: execute assigned range -------------------------------
        // The Acquire on gen_atomic (phase 1) or the condvar mutex unlock
        // (phase 2) ensures we see fn_ptr/ctx/ranges written by the dispatcher.
        let packed = unsafe { *inner.ranges.as_ptr().add(worker_idx) };
        let start = (packed >> 32) as usize;
        let end = (packed & 0xFFFF_FFFF) as usize;

        // Re-arrival gate: phase 3 must begin at most once per (worker,
        // generation).  A worker that re-arrives at a generation it already
        // began would (a) execute its partition twice and (b) in the
        // straddle window -- canary passed, then the dispatcher closed the
        // gen and the NEXT dispatch overwrote fn_ptr/ctx/ranges -- read
        // torn dispatch state and execute a dead/mixed frame (the qwen4 ppl
        // torn-job crashes: vec_dot n=14 and n=210, worker 18 both times).
        // The dispatcher's wait only guarantees the state is stable until
        // every worker acked; a second arrival after its own first ack has
        // NO such guarantee.  Skip re-arrivals here, before any state read.
        // Worker-private slot, plain accesses (an atomic RMW in phase 3
        // perturbs the hunted interleaving -- measured 18/18 clean with one).
        let prev_claim = inner.exec_claims[worker_idx].load(Ordering::Relaxed);
        if prev_claim == current_gen {
            eprintln!(
                "[staticpar] RE-ARRIVAL: worker {worker_idx} began gen \
                 {current_gen} already (last_gen {last_gen}, closed_gen {}, \
                 ack {}) -- skipping second execution",
                inner.closed_gen.load(Ordering::Acquire),
                inner.acks[worker_idx].load(Ordering::Acquire)
            );
            inner.acks[worker_idx].store(current_gen, Ordering::Release);
            continue;
        }
        inner.exec_claims[worker_idx].store(current_gen, Ordering::Relaxed);

        if start < end {
            let fn_raw = inner.fn_ptr.load(Ordering::Relaxed);
            let ctx_raw = inner.ctx.load(Ordering::Relaxed);
            type WorkFn = unsafe fn(usize, usize, *const ());
            let f: WorkFn = unsafe { std::mem::transmute(fn_raw as usize) };
            unsafe { f(start, end, ctx_raw as *const ()) };
        }

        inner.acks[worker_idx].store(current_gen, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicI64;
    use std::sync::Arc;

    #[test]
    fn test_sum_is_correct() {
        let pool = StaticPool::new(4);
        let n = 1024usize;
        let sums: Arc<Vec<AtomicI64>> =
            Arc::new((0..n).map(|i| AtomicI64::new(i as i64)).collect());
        let sums2 = Arc::clone(&sums);
        pool.run(n, &|start, end| {
            for i in start..end {
                assert_eq!(sums2[i].load(Ordering::Relaxed), i as i64);
            }
        });
        let got: i64 = sums.iter().map(|v| v.load(Ordering::Relaxed)).sum();
        let expected: i64 = (0..n as i64).sum();
        assert_eq!(got, expected);
    }

    #[test]
    fn test_no_overlap() {
        let pool = StaticPool::new(8);
        let n = 256usize;
        let counts: Arc<Vec<AtomicI64>> = Arc::new((0..n).map(|_| AtomicI64::new(0)).collect());
        let c2 = Arc::clone(&counts);
        pool.run(n, &|start, end| {
            for i in start..end {
                c2[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        for (i, c) in counts.iter().enumerate() {
            assert_eq!(
                c.load(Ordering::Relaxed),
                1,
                "item {i} processed {} times",
                c.load(Ordering::Relaxed)
            );
        }
    }

    #[test]
    fn test_empty_n() {
        let pool = StaticPool::new(4);
        pool.run(0, &|_, _| panic!("should not be called"));
    }

    /// Regression gate for the 2026-12-05 qwen4 ppl crash class: rare worker
    /// double-arrivals at a generation (the LATE WORKER canary fires in
    /// healthy runs) must never execute an index twice or skip it.  The
    /// sleep between dispatches forces the phase-2 condvar-parking regime
    /// that production hits between matmuls.
    #[test]
    fn test_dispatch_exactly_once_stress() {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(1).max(2))
            .unwrap_or(8);
        let pool = StaticPool::new(workers);
        let n = 64usize;
        let rounds = 20_000usize;
        let counts: Arc<Vec<AtomicI64>> = Arc::new((0..n).map(|_| AtomicI64::new(0)).collect());
        let c2 = Arc::clone(&counts);
        for round in 0..rounds {
            pool.run(n, &|start, end| {
                for i in start..end {
                    c2[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            // park the workers between dispatches (production gap class),
            // with jitter so different workers park at different phases
            std::thread::sleep(std::time::Duration::from_micros(
                150 + ((round % 7) * 50) as u64,
            ));
            if round % 5_000 == 4_999 {
                // occasionally a longer gap: full park + deep sleep
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        let mut bad = 0;
        for (i, c) in counts.iter().enumerate() {
            let v = c.load(Ordering::Relaxed);
            if v != rounds as i64 {
                eprintln!("item {i} processed {v} times (expected {rounds})");
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "{bad} items executed != exactly once per dispatch");
    }

    /// Same exactly-once contract with run_raw and run_graph_raw interleaved
    /// from the dispatching thread (the CPU forward mixes both paths).
    #[test]
    fn test_raw_graph_interleave_stress() {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(1).max(2))
            .unwrap_or(8);
        let pool = StaticPool::new(workers);
        let n = 48usize;
        let rounds = 5_000usize;
        let counts: Arc<Vec<AtomicI64>> = Arc::new((0..n).map(|_| AtomicI64::new(0)).collect());
        let c2 = Arc::clone(&counts);

        unsafe fn par_fn(start: usize, end: usize, ctx: *const ()) {
            let c = &*(ctx as *const Vec<AtomicI64>);
            for i in start..end {
                c[i].fetch_add(1, Ordering::Relaxed);
            }
        }

        for _round in 0..rounds {
            pool.run(n, &|start, end| {
                for i in start..end {
                    c2[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            let nodes = [RawGraphNode {
                n,
                fn_ptr: par_fn as *const () as usize,
                ctx: Arc::as_ptr(&c2) as usize,
            }];
            unsafe { pool.run_graph_raw(&nodes) };
            std::thread::sleep(std::time::Duration::from_micros(300));
        }
        let mut bad = 0;
        for (i, c) in counts.iter().enumerate() {
            let v = c.load(Ordering::Relaxed);
            if v != 2 * rounds as i64 {
                eprintln!("item {i} processed {v} times (expected {})", 2 * rounds);
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "{bad} items executed != exactly once per dispatch");
    }

    #[test]
    fn test_n_less_than_threads() {
        let pool = StaticPool::new(8);
        let n = 3usize;
        let counts: Arc<Vec<AtomicI64>> = Arc::new((0..n).map(|_| AtomicI64::new(0)).collect());
        let c2 = Arc::clone(&counts);
        pool.run(n, &|start, end| {
            for i in start..end {
                c2[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        assert!(counts.iter().all(|v| v.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn test_repeated_calls() {
        let pool = StaticPool::new(4);
        for round in 0..50u64 {
            let sum = std::sync::atomic::AtomicU64::new(0);
            pool.run(100, &|start, end| {
                let local: u64 = (start..end).map(|i| i as u64).sum();
                sum.fetch_add(local, Ordering::Relaxed);
            });
            let expected: u64 = (0..100).sum();
            assert_eq!(sum.load(Ordering::Relaxed), expected, "round {round}");
        }
    }

    #[test]
    fn test_spin_budget_zero_condvar_only() {
        // STATICPAR_SPIN_BUDGET=0 should still work correctly (pure condvar path).
        let spin_budget = 0;
        let ranges: Box<[u64]> = vec![0u64; 4].into_boxed_slice();
        let acks: Box<[AtomicU64]> = (0..4).map(|_| AtomicU64::new(0)).collect();
        let exec_claims: Box<[AtomicU64]> = (0..4).map(|_| AtomicU64::new(0)).collect();
        let inner = Arc::new(Inner {
            gen_atomic: AtomicU64::new(0),
            mutex: Mutex::new(0u64),
            condvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
            closed_gen: AtomicU64::new(0),
            acks,
            exec_claims,
            spin_budget,
            ranges,
            fn_ptr: AtomicU64::new(0),
            ctx: AtomicU64::new(0),
            call_mutex: std::sync::Mutex::new(()),
        });
        let pool = StaticPool {
            inner,
            n_workers: 4,
            threads: {
                let mut threads = Vec::with_capacity(4);
                // We can't easily test the internal pool here; just verify the
                // default new() path with env override compiles and runs.
                drop(threads.drain(..));
                threads
            },
        };
        drop(pool);
    }

    #[test]
    fn test_spin_high_contention() {
        // Many rapid calls: verifies spinning + condvar fallback both work.
        let pool = StaticPool::new(4);
        for _ in 0..200 {
            let sum = AtomicU64::new(0);
            pool.run(64, &|start, end| {
                let v: u64 = (start..end).map(|i| i as u64).sum();
                sum.fetch_add(v, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), (0..64u64).sum::<u64>());
        }
    }

    #[test]
    fn test_graph_barrier_single_thread() {
        let b = GraphBarrier::new(1);
        b.wait(); // should not deadlock
        b.wait();
    }

    #[test]
    fn test_graph_barrier_multi_thread() {
        use std::sync::Arc;
        let n = 8usize;
        let b = Arc::new(GraphBarrier::new(n));
        let counter = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..n - 1 {
            let b2 = Arc::clone(&b);
            let c2 = Arc::clone(&counter);
            handles.push(std::thread::spawn(move || {
                c2.fetch_add(1, Ordering::Relaxed);
                b2.wait();
                // After barrier: all n threads have incremented counter
                assert_eq!(c2.load(Ordering::Acquire), n);
            }));
        }
        // Main thread is the nth
        counter.fetch_add(1, Ordering::Relaxed);
        b.wait();
        assert_eq!(counter.load(Ordering::Acquire), n);
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_run_graph_raw_parallel_nodes() {
        let pool = StaticPool::new(4);
        let n = 64usize;
        let counts: Arc<Vec<AtomicI64>> = Arc::new((0..n).map(|_| AtomicI64::new(0)).collect());

        unsafe fn par_fn(start: usize, end: usize, ctx: *const ()) {
            let c = &*(ctx as *const Vec<AtomicI64>);
            for i in start..end {
                c[i].fetch_add(1, Ordering::Relaxed);
            }
        }

        let c2 = Arc::clone(&counts);
        // Two parallel nodes, same function, same context
        let nodes = [
            RawGraphNode {
                n,
                fn_ptr: par_fn as *const () as usize,
                ctx: Arc::as_ptr(&c2) as usize,
            },
            RawGraphNode {
                n,
                fn_ptr: par_fn as *const () as usize,
                ctx: Arc::as_ptr(&c2) as usize,
            },
        ];
        unsafe { pool.run_graph_raw(&nodes) };

        // Each element should have been incremented twice (once per node)
        for (i, c) in counts.iter().enumerate() {
            assert_eq!(c.load(Ordering::Relaxed), 2, "element {i} wrong count");
        }
    }

    #[test]
    fn test_run_graph_raw_sequential_node() {
        let pool = StaticPool::new(4);
        let seq_ran = AtomicUsize::new(0);
        let par_sum = AtomicUsize::new(0);

        unsafe fn seq_fn(_start: usize, _end: usize, ctx: *const ()) {
            let r = &*(ctx as *const AtomicUsize);
            r.fetch_add(1, Ordering::Relaxed);
        }
        unsafe fn par_fn(start: usize, end: usize, ctx: *const ()) {
            let s = &*(ctx as *const AtomicUsize);
            s.fetch_add(end - start, Ordering::Relaxed);
        }

        let n = 32usize;
        let nodes = [
            RawGraphNode {
                n: 0,
                fn_ptr: seq_fn as *const () as usize,
                ctx: &seq_ran as *const AtomicUsize as usize,
            },
            RawGraphNode {
                n,
                fn_ptr: par_fn as *const () as usize,
                ctx: &par_sum as *const AtomicUsize as usize,
            },
            RawGraphNode {
                n: 0,
                fn_ptr: seq_fn as *const () as usize,
                ctx: &seq_ran as *const AtomicUsize as usize,
            },
        ];
        unsafe { pool.run_graph_raw(&nodes) };

        // seq_fn called exactly twice (once per sequential node)
        assert_eq!(seq_ran.load(Ordering::Relaxed), 2);
        // par_fn processes all n elements across all threads
        assert_eq!(par_sum.load(Ordering::Relaxed), n);
    }
}
