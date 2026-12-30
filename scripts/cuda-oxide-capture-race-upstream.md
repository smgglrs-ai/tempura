# cuda-oxide: deferred `cuMemFreeAsync` racing stream-capture teardown crashes inside libcuda

Upstream-issue writeup (NVlabs/cuda-oxide). Local fix: the
capture-tolerance patches (v2+v3) — merged into the org fork's main
and pinned by tempura's git dep (`smgglrs-ai/cuda-oxide` @ tag
`v2026.12-capture`, org #10 R2, 2026-12-30; the retired tracked patch
file `scripts/cuda-oxide-capture-tolerance.patch` carried the same
diff at v2). Reproducer:
`scripts/free-capture-race-repro.rs` (a `cuda-core` example; standalone, no
tempura code).

## Summary

Every `Allocation`/`Event`/`Stream` drop retires on a single background
thread (`cuda-resource-retirement`, `cuda-core/src/completion.rs`). For
stream-ordered allocations, retirement calls `cuMemFreeAsync(ptr, stream)` on
the allocation's ORIGINAL stream — the same stream an application uses for
CUDA graph capture (`Stream::begin_capture` / `end_capture`). When the
deferred free enters the driver while `cuStreamEndCapture` is tearing down the
per-stream capture state on another thread, the driver dereferences
half-dismantled internal state and SEGFAULTs. In `CU_STREAM_CAPTURE_MODE_RELAXED`
the driver skips its cross-thread safety checks, so nothing errors out first —
the host must provide the exclusion.

## Impact

Silent process death (no Rust panic; SIGSEGV inside libcuda on the retirement
thread). Observed in production as a 1-in-3-sessions server crash, and as
repeatable test-binary crashes. The retry-on-INVALID_VALUE mitigation for the
capture window (the first local patch) makes the crash MORE likely: the
retirement thread hammers `cuMemFreeAsync` every 2 ms through the whole
capture, guaranteeing it is inside the driver the moment `end_capture` lands.

## Reproducer

`scripts/free-capture-race-repro.rs` (45 lines, pure cuda-core): allocate 128
stream-ordered buffers, drop them (retirement backlog of deferred frees), then
loop `begin_capture(RELAXED)` / `end_capture` 64x without syncing first. Crash
frequency on RTX 5090 / driver 620.70.06: SIGSEGV within seconds to ~5
minutes.

## Evidence

1. systemd-coredump of the tempura server (2026-12-06 23:04:34): two threads
   of one process fault in the same second at `0x100000558` /
   `0x10000052c` — two field-offset reads of the same freed libcuda-internal
   structure (the engine thread mid-decode-step, the retirement thread in
   `cuMemFreeAsync`).
2. Crash cores (tempura test binaries, 2026-12-06 17:22-18:34 and 2026-12-07
   00:12) all show the retirement thread inside `cuMemFreeAsync` called from
   `Allocation::drop`'s deferred cleanup, with the application thread inside
   `cuStreamSynchronize` following `end_capture`.
3. Faulting instructions (varies by timing — internal state is read
   mid-mutation):
   - `libcuda+0x4ab6b8`: `mov 0x120(%rax),%rdi` with `rax = 0` → fault at
     `0x120` (matches the kernel journal line `segfault at 120`).
   - `libcuda+0x18a7a56`: `mov 0x520(%r15),%rax; mov (%rax,%rdx,4),%r12d`
     with `rax = 1` (garbage table base from freed memory), `rdx = 0xbbc825`.
4. The crashing frees were verified legitimate: valid device pointer
   (e.g. `0x3202fd200`), valid stream handle, live `Arc<Context>` — the
   object being torn down is driver-internal capture state, not ours.

## Root cause

`completion.rs` retirement is fully asynchronous and uncoordinated with the
capture lifecycle. `cuMemFreeAsync` is a stream op on the capturing stream;
the driver rejects it with `CUDA_ERROR_INVALID_VALUE` while the capture is
ACTIVE (which the first patch retried through), but a free that enters while
`end_capture`'s teardown is mid-flight walks the per-stream capture state as
it is being dismantled → NULL/garbage dereference. RELAXED mode disables the
driver's cross-thread invalidation checks, so the call is not rejected.

## Fix (local patch v2)

A process-wide `capture_gate()` mutex in `cuda-core`:

- `Stream::begin_capture` / `Stream::end_capture` hold the gate across their
  driver calls.
- The deferred-free closure in `Allocation::drop` holds the gate across each
  `free_async`/`free_sync` attempt.
- `Event::drop`'s destroy and `RetiredStream`'s stream destroy (both
  retirement-thread driver calls) hold the gate too.

The gate is held only across single driver calls — never across a whole
capture — so frees landing while a capture is ACTIVE still fail cleanly with
`CUDA_ERROR_INVALID_VALUE` and retry (the v1 behavior). Post-fix, the
reproducer ran 19,100 rounds (128 deferred frees + 64 capture cycles each)
with zero crashes where it previously died in seconds; the tempura test
battery that crashed on first run runs clean in a loop.
