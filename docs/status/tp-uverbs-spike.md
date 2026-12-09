# tp-uverbs SPIKE status (2026-12-09, continuation session)

Branch `tp-uverbs` (off main @ d433b1c). The pure-Rust /dev/infiniband/uverbs*
transport for tp-ring — no libibverbs, no UCX, no NIXL in the data or control
path; the kernel mlx5 driver + firmware are trusted infrastructure.

## GREEN: the write-ABI control plane, end to end

Every verb now passes against the REAL kernel (GB10 6.12.0-264.el10_3,
aarch64+64K). Eight distinct ABI bugs found and fixed, one commit each (the
commit messages are the debug log):

1. in_words counts the FULL write length INCLUDING the 8-byte hdr
   (kernel verify_hdr) — padded GET_CONTEXT body was EINVAL.
2. Command numbers are the consecutive-from-zero enum
   ib_uverbs_write_cmds: REG_MR=9, CREATE_COMP_CHANNEL=17, CREATE_CQ=18,
   CREATE_QP=24, MODIFY_QP=26 (the old numbers silently addressed the WRONG
   kernel methods).
3. mlx5 alloc_ucontext V2 request (32B, inlen>=16 → bfregi->ver=2) for
   per-QP exclusive hi-class bfregs; lib_caps = MLX5_LIB_CAP_4K_UAR (the
   resp's num_uars_per_page follows the DEVICE cap; without 4K_UAR the two
   sides disagree on bfregs_per_sys_page and every bfreg window decodes to
   the wrong MMIO address).
4. bf_reg_size is a byte size (kernel already did 1<<log), not a shift.
5. alloc_pd REQUIRES the 4-byte mlx5 UHW out (the pdn) — ib_copy_to_udata
   does NOT clamp to outlen.
6. create_qp uidx must be MLX5_IB_DEFAULT_UIDX (0xffffff) on CQE-V0 contexts.
7. modify_qp's wire attr_mask is the kernel's enum ib_qp_attr_mask
   (PORT=1<<5, AV=1<<7, MIN_RNR=1<<15, SQ_PSN=1<<16, MAX_DEST=1<<17,
   DEST_QPN=1<<20), NOT the userspace IBV_QP_* bits past bit 13.
8. RDMA_WRITE is opcode 0x08 — 0x0a is SEND (mlx5dv.h); the bw stream was
   silently posting SENDs and hung on RNR NAK + rnr_retry=7 (infinite).

Plus the data-plane set: PROT_WRITE is 0x2 (the prior 0x4 = PROT_EXEC made
every UAR mapping read+exec → SIGSEGV on the doorbell); RQ WQEs are pure
dseg arrays from offset 0; the RC RDMA-write WQE is ctrl[16]->raddr[16]->
dseg[16] (ds=3 — a phantom eseg fed HW rkey 0 → silent retry hang); CQE
slots are USER-initialized (op_own = INVALID<<4) and present iff
owner==phase AND opcode!=0xf; the bfreg window decodes from the kernel's
adjust_bfregn gross index with 2 real / 4 gross slots per 4K UAR.

## GREEN: the loopback oracle twin (single process, two QPs, one CQ)

`./target/release/tp-uv [dev]` — the SAME dance as oracle/uverbs-oracle.c,
entirely over the write ABI + userspace data path: QUERY_PORT, sysfs RoCE v2
GID pick (index 6 on 9b99 = ::ffff:10.12.0.0), REG_MR (real lkey/rkey),
CREATE_COMP_CHANNEL + CREATE_CQ, two CREATE_QPs, RESET→INIT→RTR→RTS, one
posted RWQE, one signaled RDMA_WRITE_WITH_IMM (4 KiB, imm 0x11223344) via
the exclusive-bfreg BF window, comp-channel event, both CQEs polled (send
tag + recv imm), payload bit-verified, clean destroy. **UV PROBE OK, 5/5
stable on gx10-9b99.** ZERO syscalls in the post/poll data path.

## GREEN: cross-node libibverbs reference (oracle/uvpair.c)

The C twin (`gcc uvpair.c -libverbs`) exchanges [qpn|rkey|va u64|gid 16]
BE over TCP then streams plain RDMA writes. **9b99(mlx5_0) ↔ a772(mlx5_1)
= 12.09 GB/s** (1024 × 256 KiB) — above the UCX/putbw 11.6-11.7 ceiling,
the head-to-head reference number for the report. THE LESSON IT BOUGHT:
the exchange MUST carry the responder's buffer VA (remote_addr is validated
against the responder's MR registration) — both our Rust pair and the first
C twin silently fabricated VAs and the responder NAK'd REM_ACCESS forever.

## OPEN: our stack cross-node/cross-process — data LANDS, the stream stalls

The Rust pair (`tp-uv pair-server <dev> [port]` / `tp-uv bw <ip> [msg]
[total] [port]`) cross-PROCESS on one NIC (a772→itself, mlx5_1): plain 0x08
imm-writes LAND at the responder (tail-region pages verified nonzero) but
the stream completes only ~one message: the responder consumes one RWQE and
its RecvRdmaImm CQE never surfaces in the server's poll → RNR NAKs → the
infinite rnr_retry hang. C-client→our-server sees the responder CQE for
RESPONSE ERRORS (err-14 CQE polled fine) but not the imm-recv completion.
The responder-side CQE delivery for WRITE_WITH_IMM is the one remaining bug;
the responder mechanism itself is proven (error CQEs poll, data places).

Next steps, in order:
1. responder imm-recv CQE: compare our server-side CQ state vs the loopback
   receiver (same machinery in-process works!); suspect the CQ arming/
   ownership fields on the receiving side, or the CQE128/V0 layout fields.
2. once the stream completes: measure GB/s + the ~µs small-write latency
   (comp-channel fd + poll) for criteria (a)/(b).
3. tp-ring RingWire impl over uverbs (send_chunk semantics ride
   WRITE_WITH_IMM's 32-bit tag — the probe's imm path is already the ring's
   notification shape), then the N=2 bit-exact gates (c).

## Success criteria state

- (a) single-put ≥11 GB/s 9b99↔a772: libibverbs reference 12.09 ✓; ours
  pending the stream-completion fix.
- (b) event-driven completions via comp-channel fd: proven in the loopback
  probe (event + both CQEs); cross-node small-write latency not yet measured.
- (c) tp-ring N=2 gates BIT-EXACT over the uverbs wire: not started (blocked
  on (a)'s stream fix).

Artifacts: oracle/uvpair.c (the C twin), /tmp/opencode/uvpair{.c} +
uverbs-oracle{.c} on 9b99, scripts/tp-ring/sync-uverbs.sh (bundle sync),
crates/tp-ring/src/bin/tp-uv.rs (probe + pair), crates/tp-ring/src/uverbs.rs
(the transport, ~1400 lines).
