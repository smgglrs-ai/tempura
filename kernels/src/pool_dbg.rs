//! #24 pool-half root-cause instrument (TEMPURA_POOL_DEBUG=1): the
//! anchor-pool redesign's recorded stale-in_use signature -- "a fresh
//! allocation landed on a pointer whose anchor was still registered
//! in in_use (TAKE-insert at ptr P, no intervening RET, then a POP
//! returning a different tensor object at P)" -- named live, on the
//! three qwen4 LIFO pools (qsa/q4/gdn).
//!
//! One stderr line per pool event when TEMPURA_POOL_DEBUG is set, and
//! DANGER flags (with a one-time backtrace) for the two corruption
//! patterns that produce that signature:
//!   * STALE-INSERT -- take_buf's in_use.insert finds the ptr already
//!     registered: an in-flight anchor's memory was freed outside the
//!     protocol and the allocator handed the SAME ptr to a new anchor.
//!   * POOLED-IN-FLIGHT -- a class-stack pop returns a ptr in_use
//!     still holds: the anchor is both pooled and in-flight.
//!   * PUT-NONVIEW -- put_buf received a tensor whose size != the
//!     view size n: the engine ret'd a non-view (an owning/foreign
//!     tensor) -- `drop(t)` inside put_buf then frees memory the pool
//!     still believes is anchored.
//! #[track_caller] on put_buf/ret_arc names the calling engine path.

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TEMPURA_POOL_DEBUG").is_ok())
}

pub(crate) fn log(
    pool: &str,
    event: &str,
    ptr: usize,
    n: usize,
    at: &std::panic::Location<'_>,
) {
    if on() {
        eprintln!("[pool-dbg {pool}] {event} ptr={ptr:#x} n={n} at={at}");
    }
}

/// The corruption patterns fire the finding ALWAYS (never gated) once
/// the instrument is on; the FIRST occurrence also dumps a backtrace
/// so the freeing path is named without a debugger.
pub(crate) fn danger(
    pool: &str,
    event: &str,
    ptr: usize,
    n: usize,
    at: &std::panic::Location<'_>,
) {
    if !on() {
        return;
    }
    eprintln!("[pool-dbg {pool}] DANGER {event} ptr={ptr:#x} n={n} at={at}");
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        eprintln!("[pool-dbg] first DANGER backtrace follows:");
        eprintln!("{}", std::backtrace::Backtrace::force_capture());
    });
}
