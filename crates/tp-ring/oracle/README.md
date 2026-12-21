# uverbs oracle — the libibverbs ground truth for the pure-Rust uverbs spike

Branch `tp-uverbs`. This is the ONE surviving artifact of the first spike
agent (terminal restart, 2026-12-09), adopted here so it can never again
live only in `/tmp` on a GB10.

## What it is

`uverbs-oracle.c` is a COMPLETE working RDMA dance written against
libibverbs only — no NIXL, no UCX: context open, RoCE v2 GID pick via
sysfs (preferring the IPv4-mapped gid), PD, MR, comp channel + CQ, two RC
QPs loopback-connected through INIT/RTR/RTS on one device, one
`RDMA_WRITE_WITH_IMM` + comp-channel event + CQE poll + payload check.
Everything the spike's `UvWire` needs, nothing more.

## How the Rust port is validated (the zeolite playbook)

The kernel uverbs ABI is a *write()* ABI: every verb is one `write()` to
`/dev/infiniband/uverbs*` carrying [cmd_hdr | core struct | provider UHW
bytes]. Running the oracle under strace captures the exact byte layout of
every command; `crates/tp-ring/src/uverbs.rs` must produce byte-identical
command streams at every step (modulo kernel-assigned handles/ids). Any
divergence shows up as a failing syscall or a diffed write.

```sh
gcc -O2 -o uverbs-oracle uverbs-oracle.c -libverbs
strace -f -e trace=write,read -x -s 512 ./uverbs-oracle mlx5_0
```

The `ib_user_verbs.h` + `mlx5-abi.h` copies here are PINNED to
gx10-9b99's kernel uapi (`/usr/include/rdma/`, md5-verified
f063d32616e5bfdffc1fe69f6e61efef / 62b1409c523ff8d0481ed35068d5b874,
RHEL 10.3 aarch64) — the ABI structs in the Rust module are transcribed
1:1 from THESE files, not from memory of the API.

## Spike scope (recorded non-goals)

Multi-transport fallback, UCX connection generality, reconnect semantics
beyond the wire trait, the PD path (NIXL by decision), non-mlx5. Success
criteria (binary): (a) single-put >= 11 GB/s 9b99<->a772 pinned mlx5,
(b) event-driven completions via the comp-channel fd with measured
small-write latency, (c) tp-ring's N=2 gates bit-exact over the uverbs
wire.
