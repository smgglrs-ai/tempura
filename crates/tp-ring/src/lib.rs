//! # tp-ring — chunked ring reduce-scatter + allgather over NIXL/UCX
//!
//! The TP phase's collective primitive (round 22). `N` ranks hold one f32
//! buffer each; after [`driver::run_allreduce`] every rank holds the
//! element-wise sum of all buffers, bit-identically across ranks and
//! bit-identical to the order-faithful reference ([`reference::ring_reference`]).
//!
//! This crate is ENGINE-INDEPENDENT by design: origin/main does not build on
//! aarch64 yet (unmerged port branches), so the ring is developed, gated and
//! measured here, on both x86 and the GB10s, and wired onto
//! `tempura-kernel-api`'s `AllReduce` trait in round 23+.
//!
//! ## Protocol
//!
//! Classic ring allreduce in two phases over `2N-2` synchronous logical
//! steps (global step `t = 0 .. 2N-3`):
//!
//! - **reduce-scatter** (`t < N-1`): each rank sends one chunk per step and
//!   adds the chunk received from its predecessor into its own buffer.
//! - **allgather** (`N-1 <= t`): each rank circulates fully-reduced chunks
//!   (written directly into the successor's data buffer, no local copy).
//!
//! The load-bearing identity: at global step `t`, rank `r` sends chunk
//! `send_chunk(r, t) = (r - t) mod N` — one formula covering both phases —
//! and receives chunk `(r-1-t) mod N` from its predecessor, which is exactly
//! the chunk it will send at step `t+1`. Consequences:
//!
//! - After reduce-scatter, rank `r` owns the fully reduced chunk
//!   `(r+1) mod N`; allgather then rotates ownership around the ring.
//! - Per rank, the wire volume is `2 * (N-1)/N * M` bytes — the optimal
//!   ring bound.
//! - **The f32 reduction order is deterministic and IS the spec**: element
//!   `e` of chunk `c` is summed left-to-right along the ring starting at
//!   rank `c` (`x_c + x_{c+1} + ... + x_{c+N-1}`, indices mod N), each rank
//!   contributing exactly one add. [`reference::ring_reference`] mirrors this
//!   order exactly (same chunk boundaries, same per-element add sequence),
//!   so the distributed ring is gated BIT-EXACT against it — not against
//!   naive full-buffer summation, whose rounding differs (the tolerance-class
//!   gap vs naive summation is recorded, not hidden).
//!
//! ## Synchronization
//!
//! The p24 KV-transfer machinery (double-buffered arena + ack word + remote
//! reads) is reused in SHAPE but not in code: ring traffic is continuous
//! per-link writes to a fixed successor, so the crate uses a **dedicated
//! per-link ring discipline**:
//!
//! - Each rank owns a *stage* buffer of `slots` slots; a reduce-scatter
//!   segment with per-link RS sequence number `rs` lands in slot
//!   `rs % slots` at the successor, with a NIXL notification carrying the
//!   segment's global tag (used for ordering only).
//! - **Backpressure** (slot-reuse safety): after consuming a reduce-scatter
//!   segment the receiver writes its monotone consumed-count into the
//!   PREDECESSOR's registered ack word with a tiny reverse NIXL Write (no
//!   notification); the sender polls its own ack word locally (volatile
//!   read) and may post segment `seq` only once `ack >= seq - slots + 1`.
//!   Allgather segments write directly into unique data-buffer ranges and
//!   need no slots or acks.
//! - **Data-dependency gating** (correctness of the sum, not just memory
//!   safety): rank `r` may send segment `j` of step `t` only after it has
//!   consumed segment `j` of step `t-1` — the arrival it will fold into
//!   that very chunk. Because send/recv segment partitions of a step
//!   partition the SAME chunk, the gate is exact and segments pipeline
//!   freely within a step (v1's pipelining; deeper overlap across steps
//!   would need per-chunk dependency tracking and is not attempted).
//! - Arrivals may be delivered out of notification order; the driver keeps
//!   a reorder buffer keyed by `seq` and processes strictly in order.
//!
//! v1 keeps everything else simple: one NIXL Write per segment, one ack
//! Write per consumed segment (pooled, completion-gated), single-threaded
//! poll loops per rank process.
//!
//! ## Chunking
//!
//! Chunks: `N` per buffer (remainder elements spread over the first
//! chunks). Chunks are further split into contiguous segments of at most
//! `seg_elems` elements — the pipelining granularity. TP message shapes
//! (`hidden_size * tokens * 4B`) are small: 1/4/16/64/256 KiB and 1/4 MiB
//! are the gate/bench sweep.
//!
//! ## Bootstrap
//!
//! A coordinator TCP sidecar (pure std, [`bootstrap`]) collects each rank's
//! NIXL local metadata plus the registered addresses of its data/stage/ack
//! buffers and broadcasts all entries; ranks then load only their
//! successor's and predecessor's metadata. Same pattern as p24's
//! `MdExchange::Tcp`, specialized to the ring.
//!
//! ## Layout
//!
//! - [`schedule`]: pure topology math (chunking, segmentation, the send
//!   schedule) — no I/O, unit- and Kani-testable.
//! - [`reference`]: the order-faithful reference simulator (the spec).
//! - [`driver`]: the collective engine, generic over [`driver::RingWire`].
//! - [`mem`]: an in-process `RingWire` (threads + channels) so the full
//!   driver logic is gated in `cargo test` with no NIXL install.
//! - [`nixl`] (feature `nixl`): the real transport + the multi-process
//!   `tp-ring` binary (coordinator / rank gate / bench).

pub mod alltoall;
pub mod bootstrap;
pub mod driver;
pub mod mem;
pub mod prof;
pub mod reference;
pub mod schedule;

#[cfg(feature = "nixl")]
pub mod nixl;

/// ROUND 33 — the composite wire-buffer registration (GPU phase round 2):
/// host wire buffers that the NIC (RDMA) and the SMs (cuMemHostRegister
/// DEVICEMAP) share with zero staging. CUDA via runtime dlopen, zero deps;
/// degrades to CPU-only on CUDA-less hosts.
#[cfg(feature = "uverbs")]
pub mod composite;

#[cfg(feature = "uverbs")]
pub mod uverbs;
#[cfg(feature = "uverbs")]
pub mod uvwire;
