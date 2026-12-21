# tp-uverbs SPIKE — CLOSE-OUT (2026-12-09, close-out session)

Branch `tp-uverbs` (off main @ d433b1c), 59 commits. The pure-Rust
/dev/infiniband/uverbs* transport for tp-ring — no libibverbs, no UCX, no
NIXL in the data or control path; the kernel mlx5 driver + firmware are
trusted infrastructure.

## VERDICT: GO (full pure-Rust transport round), with two named risks

The spike's core claims are proven on the real GB10 fabric:

- The FULL write-ABI control plane works (GET_CONTEXT v2, ALLOC_PD w/ UHW,
  REG_MR, CREATE_COMP_CHANNEL, CREATE_CQ, CREATE_QP, MODIFY_QP transitions,
  userspace WQ/CQ/dbrec/UAR plumbing) — TWELVE distinct ABI bugs found and
  fixed, each kernel-source-cited.
- The data plane is BETTER than the UCX/NIXL stack it would replace:
  cross-node small-write completion latency **3.5 µs p50** (poll path, zero
  syscalls) vs the ~65 µs nixl chain class — **~18x**; event-driven
  (comp-channel) **13.2 µs p50**.
- Cross-node single-put bandwidth **9.4–12.0 GB/s** run-to-run (best 11.95)
  over WRITE_WITH_IMM — the ring's actual notification wire — vs the
  C-libibverbs twin's 12.09 and UCX/putbw's 11.6–11.7 ceiling.

## THE OPEN ITEM FROM THE HAND-OFF IS CLOSED — the CQE gap was the CQ SIZING BUG (ABI bug 9)

Hand-off state: imm-write payloads LAND at the responder but the responder's
RecvRdmaImm CQE never surfaces; RNR stall after ~one message. The hunting
kit (imm ledger, raw CQ dump, client stall dump) rewrote the picture: the
responder DID surface its CQEs (imm = 0..63 exactly, no dups), the responder
re-armed correctly, and the stall was **HW CQEs landing BEYOND our buffer**:

**mlx5 create_cq computes `ncqe = pow2(entries + 1)` and reports
`ibcq.cqe = ncqe - 1`** (observed: our request of 256 → kernel_cqe 511 → a
512-slot HW CQ). Our buffer + poll wrap were sized to the raw request, so
every CQE past index n-1 landed PAST the allocation — invisible CQs *and*
heap corruption (the glibc `_int_malloc` assert at the server's stall panic).
This one bug explained the whole failure shape: the responder's CQEs 64..127
invisible → its re-arm loop dead → RNR stall at exactly the RWQE arm.
Fix: request `n-1` entries (ncqe = pow2(n) = exactly n) and ASSERT the
kernel's returned cqe — a sizing disagreement now fails loudly.

## Data-plane discipline bugs found this session (ABI bugs 10–12)

10. **The error-CQE syndrome lives at bytes 0x32/0x33** (`struct
    mlx5_err_cqe`), not DW0 — our error reads printed "synd 0x0" garbage.
    With the right offset the plain-write failures decoded as syndrome 0x05
    (WR_FLUSH_ERR, QP-to-error) + vendor 0xf9.
11. **WC-barrier discipline** (aarch64): the provider calls
    `mmio_flush_writes()` after EVERY doorbell (= `dsb oshst`, OUTER-
    shareable — Rust's `fence(SeqCst)` is only `dmb ish`, invisible to the
    device) and `mmio_wc_start()` (= `dsb ishst`) before the ring. Without
    it, back-to-back 8-byte BF doorbells toggling two 256B-apart windows can
    be consumed out of order (the provider's own documented race) —
    intermittent req_remote_invalid_request + zero completions, flaking
    between identical runs. Fixed exactly as the provider does it.
12. **Post the full WQE through the BlueFlame window** (`mlx5_bf_copy`
    semantics: copy the whole 64B WQEBB; the leading 8 bytes double as the
    doorbell), not the 8-byte db-only ring. The db-only path executed
    ≤64KiB writes fine but a ≥96KiB PLAIN 0x08 write drew an invalid-request
    NAK; the C twin (always bf-copy, since size ≤ bf_buf_size/16) never
    showed it. With the bf-copy, imm writes work at every size tested
    (64B .. 1MiB).

## GREEN: the Rust cross-node pair (the spike's (a) target)

`tp-uv pair-server <dev> [port]` / `tp-uv bw <ip> [msg] [total] [port]` over
9b99(mx5_0) ↔ a772(mlx5_1, 10.12.0.0/31): TCP bootstrap exchange
[qpn|rkey|VA|gid] (the VA is MANDATORY — remote_addr is validated against
the responder's MR registration), then a stream of 256KiB WRITE_WITH_IMM,
re-arming responder, end-marker e2e. Byte-complete 2GiB streams
(imm tag ledger 0..8191 exact, no dups, 0 errors). UV_PROBE still 5/5 green
on 9b99 after every fix.

## REMAINING ANOMALIES (named risks for the wire round — NOT on the ring's path, but unexplained)

R1. **Plain 0x08 RDMA-write bursts with ≳4–8 MiB in flight** (e.g. 32×256KiB
    back-to-back): deterministic invalid-request NAK →
    responder QP to ERROR (synd 0x05 flush of all armed RWQEs), requester
    frozen without CQEs. Single/≤16 bursts and every size ≤64KiB work.
    WRITE_WITH_IMM is immune at every tested shape. The ring never posts
    plain writes (its notification design IS the imm), so this is off-path —
    but it means the db-only/plain-write path is not fully understood.
R2. **Racy withheld-completions tail at ≥512KiB messages / deep windows**:
    the last ~25–60 requester completions can be withheld despite ALL data
    being delivered in RC order (responder ledger complete, marker seen).
    One comp-channel event fires; a bare rerun often passes. Never observed
    at 256KiB×window-64 (the standing shape, 6/6 + many clean 2GiB streams).
    Suspect the BF-capture/two-half interplay at high in-flight bytes; the
    wire round should pin this (its allgather runs deeper windows).

## Success criteria state

- (a) single-put ≥11 GB/s 9b99↔a772: **MET on best runs** over the Rust pair
  (11.95 / 11.57 / 11.08 observed; run-to-run 9.4–12.0 at 256KiB imm
  messages, depth-256 responder arm) — C-libibverbs twin reference 12.09.
  256KiB is also the measured UCX putbw-class shape (11.6–11.7 ceiling).
- (b) event-driven completions via comp-channel fd: **GREEN + measured** —
  `tp-uv lat <ip>`: 64B imm cross-node p50 **3.5 µs** (poll) / **13.2 µs**
  (comp-event; p99 148 µs — event-fd wake jitter), 4KiB: **5.0 / 16.8 µs**.
  vs the ~65 µs nixl chain class. Zero syscalls in the poll path.
- (c) tp-ring RingWire on uverbs + N=2 bit-exact gates: **NOT STARTED** —
  scoped next round (below). All primitives are in hand: WRITE_WITH_IMM's
  32-bit imm IS the ring's notification tag; the CQ poll is the arrival
  source; the TCP bootstrap (bootstrap.rs) carries the metadata if extended
  with [qpn|rkey|va|gid] per registered region (the pair already proves the
  exchange). Estimated 1–2 focused rounds: UvWire (~8 RingWire methods over
  per-peer QP pairs — NixlWire's structure less the NIXL machinery), the
  in-process N=2 gate (two UvContexts loopback, like the probe), then the
  9b99↔a772 pair driven by scripts/tp-ring/run-gb10-pipeline.sh.

## The head-to-head table (the spike's deliverable)

| metric (9b99↔a772, verbs fabric) | UCX/NIXL (p24/tp-ring rounds) | uverbs C twin (libibverbs) | uverbs RUST pair (this spike) |
|---|---|---|---|
| raw single-put ceiling (putbw class) | 11.6–11.7 GB/s | 12.09 GB/s | 9.4–12.0 GB/s (best 11.95; 256KiB imm, depth 256) |
| small-write completion latency | ~65 µs (nixl chain class) | n/a | **3.5 µs p50 poll** (64B; 4KiB 5.0 µs), 13.2 µs comp-event |
| syscalls per post/poll | backend progress machinery (UCX workers) | provider | **zero** |
| ring collective GB/s (standard shapes) | cross-node decode collective 47 µs; large shapes ~1.2 GB/s (round-24 measured; the dependency-gated lockstep + nixl per-post flush tax) | n/a | **CLOSED 2026-12-10 by the UvWire round (docs/status/current.md)**: cross-node N=2 collectives — decode shapes (1-64 KiB) 7.5-21 µs vs nixl's 37-58 (2.7-5.2x); 256 KiB collective 43.7 µs = 6.0 GB/s app vs nixl 0.77-1.07 (6x); 4 MiB 956-1552 µs vs nixl 3213 (2.1-3.4x). Bit-exact gates + cross-wire byte-identical checksums; the flip evidence is complete |

## Honest cost accounting

59 commits, of which this close-out session added 13 (12 counted bugs +
the hunting kit: the R1/R2 anomalies were FOUND with it). Dragon-blood
inventory: the 8 control-plane bugs (hand-off), the data-plane set
(PROT_WRITE, RQ WQE layout, phantom eseg/rkey 0, CQE slot init, CQE owner
polarity), and now the CQ pow2+1 sizing, the error-syndrome offset, the
aarch64 WC flush, and the BF full-WQE copy. The cost trend is what matters
for the go/no-go: control plane is CLOSED (every remaining verb works
bit-exact against the kernel), and the last session's bugs were data-plane
*discipline* (barrier/ordering/geometry) — the class a Wire impl now
inherits for free because the primitives carry it. The full-wire remaining
cost estimate: 1–2 rounds for RingWire + gates (see (c)), plus pinning R1/R2
down (bounded work: neither reproduces on the standing 256KiB/window-64
shape).

## Go/no-go

**GO.** The transport replaces a ~65 µs completion chain with 3.5 µs, holds
parity with the C provider's bandwidth, and needs no new ABI dragons for
the wire — (c) is application plumbing over proven primitives. Conditions:
(a) keep the 256KiB/window-64 class as the ring's v1 shape until R2 is
pinned; (b) the plain-write R1 anomaly gets a bounded root-cause round if
any consumer ever needs plain writes (the ring does not).

Artifacts: oracle/uverbs-oracle.c (loopback ground truth),
oracle/uvpair.c (the C twin), crates/tp-ring/src/uverbs.rs (the transport),
crates/tp-ring/src/bin/tp-uv.rs (probe, pair, t-burst, lat),
scripts/tp-ring/sync-uverbs.sh (bundle sync), run scripts
/tmp/opencode/uvserve.sh (9b99) + /tmp/opencode/uvrun.sh (a772) from this
session.
