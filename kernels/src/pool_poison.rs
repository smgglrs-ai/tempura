//! Ignition-hunt instrument (docs/status 2026-12-10f): fill-on-take
//! poison for the size-keyed LIFO scratch pools of the qwen4 device
//! paths. The prefill-ignition class is a read of pooled/reused device
//! memory whose content was zero-filled only at CREATION (`api::zeros`)
//! or never (the capture-legal raw-alloc path in `take_buf`) -- so a
//! read-before-write silently consumes whatever the driver recycled.
//! Under `TEMPURA_Q4_POISON=1` every pool checkout (reuse pop AND raw
//! alloc, plus fresh zeros under `..._FRESH=1`) is re-filled with a
//! per-pool pattern byte FIRST; any read-before-write then reads the
//! pattern instead of stale content, the divergence becomes
//! deterministic, and the pattern byte in the diverging values names
//! the guilty pool.
//!
//! Knobs (env):
//! - `TEMPURA_Q4_POISON=1` -- enable. Pools covered by default: q4, gdn,
//!   qsa (kernels) + mla (engine mla_take_buf).
//! - `TEMPURA_Q4_POISON_POOLS="q4,gdn,qsa,mla"` -- restrict to a subset.
//! - `TEMPURA_Q4_POISON_BYTE=0x5A` -- override the pattern byte for
//!   every enabled pool (defaults: q4=0x5A gdn=0xA5 qsa=0xC3 mla=0x96).
//! - `TEMPURA_Q4_POISON_FRESH=1` -- also poison FRESH eager `api::zeros`
//!   allocations (finds read-of-creation-zero reliance: sites whose
//!   correctness depends on the one-time zeros, e.g. pad tails).
//! - `TEMPURA_Q4_POISON_LOG=1` -- one stderr line per poisoned checkout
//!   (pool, kind, elems, event id); the event id + pool pinpoints the
//!   take a diverging read came from when combined with a stage ladder.
//!
//! Capture legality: the fill is `cuMemsetD8Async` (stream-ordered), the
//! same op the capture-legal allocs already pair with -- during a graph
//! capture the fill is captured and replays before each in-graph use.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use cuda_core::Stream;

const DEFAULT_POOLS: &[&str] = &["q4", "gdn", "qsa", "mla"];

fn default_byte(pool: &str) -> u8 {
    match pool {
        "q4" => 0x5A,
        "gdn" => 0xA5,
        "qsa" => 0xC3,
        "mla" => 0x96,
        _ => 0x69,
    }
}

struct Config {
    on: bool,
    pools: Vec<String>,
    byte_override: Option<u8>,
    fresh: bool,
    log: bool,
}

static CONFIG: OnceLock<Config> = OnceLock::new();
static EVENT: AtomicU64 = AtomicU64::new(0);

fn config() -> &'static Config {
    CONFIG.get_or_init(|| {
        let on = std::env::var("TEMPURA_Q4_POISON").as_deref() == Ok("1");
        let pools = std::env::var("TEMPURA_Q4_POISON_POOLS")
            .map(|s| {
                s.split(',')
                    .map(|p| p.trim().to_ascii_lowercase())
                    .collect()
            })
            .unwrap_or_else(|_| DEFAULT_POOLS.iter().map(|s| s.to_string()).collect());
        let byte_override = std::env::var("TEMPURA_Q4_POISON_BYTE")
            .ok()
            .and_then(|s| u8::from_str_radix(s.trim_start_matches("0x"), 16).ok());
        let fresh = std::env::var("TEMPURA_Q4_POISON_FRESH").is_ok();
        let log = std::env::var("TEMPURA_Q4_POISON_LOG").is_ok();
        Config {
            on,
            pools,
            byte_override,
            fresh,
            log,
        }
    })
}

/// Pattern byte for `pool` when poisoning is enabled for it.
pub fn pattern_byte(pool: &str) -> Option<u8> {
    let c = config();
    if !c.on || !c.pools.iter().any(|p| p == pool) {
        return None;
    }
    Some(c.byte_override.unwrap_or_else(|| default_byte(pool)))
}

pub fn fresh_enabled(pool: &str) -> bool {
    let c = config();
    c.on && c.fresh && c.pools.iter().any(|p| p == pool)
}

/// Fill `[n_elems]` f32 at `ptr` with the pool's pattern. `kind` is the
/// checkout class ("pop", "raw", "fresh") used by the log line.
pub fn poison_fill(
    pool: &str,
    kind: &str,
    n_elems: usize,
    ptr: cuda_core::sys::CUdeviceptr,
    stream: &Arc<Stream>,
) {
    let Some(byte) = pattern_byte(pool) else {
        return;
    };
    if kind == "fresh" && !fresh_enabled(pool) {
        return;
    }
    // ignition2: size-class filter -- TEMPURA_Q4_POISON_SIZES
    // (comma list of element counts) takes precedence; else
    // TEMPURA_Q4_POISON_MIN_N / _MAX_N (inclusive bounds in ELEMENTS).
    {
        static SIZES: std::sync::OnceLock<Option<Vec<usize>>> = std::sync::OnceLock::new();
        static MIN: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        static MAX: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let sizes = SIZES.get_or_init(|| {
            std::env::var("TEMPURA_Q4_POISON_SIZES")
                .ok()
                .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        });
        if let Some(list) = sizes {
            if !list.contains(&n_elems) {
                return;
            }
        } else {
            let min = *MIN.get_or_init(|| {
                std::env::var("TEMPURA_Q4_POISON_MIN_N")
                    .ok()
                    .and_then(|s| s.parse().ok())
            });
            let max = *MAX.get_or_init(|| {
                std::env::var("TEMPURA_Q4_POISON_MAX_N")
                    .ok()
                    .and_then(|s| s.parse().ok())
            });
            if min.map_or(false, |m| n_elems < m) || max.map_or(false, |m| n_elems > m) {
                return;
            }
        }
    }
    unsafe {
        cuda_core::memset_d8_async(ptr, byte, n_elems * 4, stream)
            .expect("pool_poison: fill failed");
    }
    if config().log {
        let ev = EVENT.fetch_add(1, Ordering::Relaxed);
        eprintln!("[poison] ev={ev} pool={pool} kind={kind} n={n_elems} byte=0x{byte:02X}");
    }
}
