//! Optional profiling accumulators, enabled by `TP_RING_PROF=1`.
//!
//! Zero-cost when disabled (one relaxed atomic load per check). Two layers:
//! aggregate counters (ns + call counts per API/post phase, dumped as one
//! line per process) and the per-tag TIMELINE (post/completion instants on
//! the sender, notif-seen instants on the receiver, printed to stderr as
//! `TP_RING_TAG ...` lines) — cross-process joinable on one host because
//! CLOCK_MONOTONIC is system-wide (Instant's clock; we export it via
//! SystemTime only for convenience of correlation, same box, idle runs).
//!
//! Round 24 uses this to decompose the ~3.5 ms/collective decode cost
//! before choosing a batching design.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

pub const XFER_CREATE: usize = 0;
pub const XFER_POST: usize = 1;
pub const GET_NOTIFS: usize = 2;
pub const TAKE_NOTIFS: usize = 3;
pub const XFER_STATUS: usize = 4;
pub const ACK_POST: usize = 5;
pub const COLLECTIVE_WALL: usize = 6;
pub const COPY_IN: usize = 7;
pub const COPY_OUT: usize = 8;
pub const REDUCE_FOLD: usize = 9;
/// High-water mark of concurrent in-flight DATA posts (max, not sum).
pub const MAX_INFLIGHT_POSTS: usize = 10;
/// High-water mark of in-flight DATA bytes.
pub const MAX_INFLIGHT_BYTES: usize = 11;
pub const N_KINDS: usize = 12;

const NAMES: [&str; N_KINDS] = [
    "xfer_create",
    "xfer_post",
    "get_notifs",
    "take_notifs",
    "xfer_status",
    "ack_post",
    "collective_wall",
    "copy_in",
    "copy_out",
    "reduce_fold",
    "max_inflight_posts",
    "max_inflight_bytes",
];

static ENABLED: AtomicBool = AtomicBool::new(false);
static INIT: AtomicBool = AtomicBool::new(false);
static NS: [AtomicU64; N_KINDS] = [const { AtomicU64::new(0) }; N_KINDS];
static COUNT: [AtomicU64; N_KINDS] = [const { AtomicU64::new(0) }; N_KINDS];

pub fn enabled() -> bool {
    if !INIT.load(Ordering::Relaxed) {
        let on = std::env::var("TP_RING_PROF")
            .map(|v| v != "0")
            .unwrap_or(false);
        ENABLED.store(on, Ordering::Relaxed);
        INIT.store(true, Ordering::Relaxed);
    }
    ENABLED.load(Ordering::Relaxed)
}

pub fn add(kind: usize, ns: u64) {
    NS[kind].fetch_add(ns, Ordering::Relaxed);
    COUNT[kind].fetch_add(1, Ordering::Relaxed);
}

/// High-water mark: keep the maximum (reported as total_ms = the max value
/// in MILLISECONDS-scale-free units — read total_ms/1e3 as the raw count
/// for these kinds; the dump labels them via NAMES).
pub fn max(kind: usize, val: u64) {
    NS[kind].fetch_max(val, Ordering::Relaxed);
    COUNT[kind].fetch_add(1, Ordering::Relaxed);
}

/// A timed section guard: `let _g = prof::time(prof::XFER_CREATE);`
pub struct Guard(Option<(Instant, usize)>);

pub fn time(kind: usize) -> Guard {
    Guard(if enabled() {
        Some((Instant::now(), kind))
    } else {
        None
    })
}

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some((t0, k)) = self.0 {
            add(k, t0.elapsed().as_nanos() as u64);
        }
    }
}

fn sys_ns() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// Sender side: segment `tag` was posted / its write completed.
pub fn tag_posted(tag: u64) {
    if enabled() {
        eprintln!("TP_RING_TAG tag={tag} posted={}", sys_ns());
    }
}

pub fn tag_completed(tag: u64) {
    if enabled() {
        eprintln!("TP_RING_TAG tag={tag} completed={}", sys_ns());
    }
}

/// Receiver side: notification for `tag` was parsed.
pub fn tag_notif_seen(tag: u64) {
    if enabled() {
        eprintln!("TP_RING_TAG tag={tag} notif_seen={}", sys_ns());
    }
}

/// Receiver side: `tag` consumed (folded / applied) — the moment the loop
/// actually made progress on it.
pub fn tag_consumed(tag: u64) {
    if enabled() {
        eprintln!("TP_RING_TAG tag={tag} consumed={}", sys_ns());
    }
}

pub fn dump(tag: &str) {
    if !enabled() {
        return;
    }
    for k in 0..N_KINDS {
        let c = COUNT[k].load(Ordering::Relaxed);
        if c == 0 {
            continue;
        }
        let ns = NS[k].load(Ordering::Relaxed);
        if k == MAX_INFLIGHT_POSTS || k == MAX_INFLIGHT_BYTES {
            eprintln!(
                "TP_RING_PROF {tag} kind={} samples={} max={}",
                NAMES[k], c, ns
            );
        } else {
            eprintln!(
                "TP_RING_PROF {tag} kind={} calls={} total_ms={:.3} mean_us={:.2}",
                NAMES[k],
                c,
                ns as f64 / 1e6,
                ns as f64 / c as f64 / 1e3,
            );
        }
    }
}
