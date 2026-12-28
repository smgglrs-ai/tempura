# TLA+ Formal Specifications

Formal models of tempura's runtime state machines, checked with TLC.

## BatchScheduler

**File:** `BatchScheduler.tla` / `BatchScheduler.cfg`

Formal model of the batch scheduler (`server/src/batch.rs`).

### What it models

The three queues plus the p24 swap and failure tiers:

| Queue | Rust field | Priority |
|-------|-----------|----------|
| `preempted` | `BatchScheduler::preempted` | Highest (drained first) |
| `queue` | `BatchScheduler::pending` | Normal |
| `running` | `BatchScheduler::active` | Currently executing |
| `swapped` | swap tier (`mark_swapped`/`mark_resident`, p24-kv-swap) | Re-admitted under contiguity pressure |
| `failed` | the stall-timeout / un-fittability fast-fail path | Terminal |

Each running sequence owns exactly one CONTIGUOUS run of pages inside a
`PAGE_COUNT`-page universe (the `owner` function); run lengths are
HETEROGENEOUS (`SMALL_LEN`/`LARGE_LEN` classes — the heterogeneity is
load-bearing: with one uniform length every fragmentation state that
blocks admission also has no hole fitting any victim, and TLC action
coverage came back `Compact 0:0`). The current standing model (the
2026-12-10 compaction rework, `139d463e`/`2edbfe06`):
`REQ_IDS = {r1..r5}`, `PAGE_COUNT = 10`, two run classes
(`SMALL_RUNS = {r1, r4}`, `SMALL_LEN = 1`, `LARGE_LEN = 2`),
`UNFITTABLE = {}`.

### Verified properties

**Safety invariants** (hold in every reachable state):

- `TypeOK`, `Safety`
- `KvUsageInvariant` — `kv_slots_used` equals `|running|`
- `KvBoundInvariant` — `kv_slots_used ≤ KV_SLOTS_MAX`
- `NoDoubleSchedule` — no request id in both `queue`/`preempted` and `running`
- `NoDoubleResident` — a sequence is running XOR swapped, never both, and never queued while swapped
- `CompletedNeverRunning` — completed requests never re-enter any queue
- `FailedTerminal` — failed requests never reappear anywhere
- `BatchSizeBound` — `|running| ≤ MAX_BATCH_SIZE`
- `PagesWellFormed` — every running sequence owns exactly one contiguous run of its class length; pages are conserved and runs pairwise disjoint

**Liveness properties** (weak fairness of the action groups):

- `AllEventuallyResolved` — every enqueued request eventually completes or fails (completes-or-fails, matching the engine's stall timeout + fast-fail)
- `SwappedEventuallyResumes` — no starvation of the DRAM tier: every swapped sequence eventually resumes, compacts, or fails

### Key modelling decisions

- `Compact` relocates one live run with a strictly-coalescing yield; `WF(CompactAction)` restores Admit/SwapIn enabledness wherever a compacting move exists. `FailWaiting`/`FailSwapped` are the stall-timeout arms of the two tiers.
- Priority within preemption is non-deterministic; the invariants hold regardless of eviction choice.

### TLC model size (measured)

The standing model's full check (tla2tools v1.8.0, 4 workers, laptop,
the org #5 TLC-gate wiring round, 2026-12-25 — the run behind
`.github/workflows/tlc.yml` and its manifest):

```
8,030,622 states generated, 274,614 distinct states found, 0 states left on queue.
The depth of the complete state graph search is 17.
Model checking completed. No error has been found.   [07min 39s]
```

Action coverage at the fixpoint: `Compact` 4104 / `FailSwapped` 360
firings (the 2026-12-10 compact round's recorded coverage — the
`Compact 0:0` vacuity the coverage check exists to catch is gone).
CI runs the same check on this org's 2-core/7 GB runners (2 workers,
~1.75 GB heap): expect ~2-2.5x the laptop wall clock (~16-25 min) —
`timeout-minutes: 60` keeps ≥2x headroom. The three other gates are
seconds-scale: `KvTransfer` 2,185 distinct states,
`KvTransferLiveness` the same space under `FairSpec`,
`SpeculativeDecoding` 20 distinct states. The pre-2026-12-10 model's
"149 states generated, 77 distinct states" (3 requests / 2 slots) is
RETIRED — do not cite it; a new cfg must be added to the CI manifest
by hand (auto-enumeration would hard-fail on `KvTransferLiveness.cfg`'s
config-without-spec pairing).

### Running TLC

Requirements: Java ≥ 11, `tla2tools.jar`.

```bash
cd tla/

# Parse only (SANY)
java -cp ~/.local/share/tlaplus/tla2tools.jar tla2sany.SANY BatchScheduler.tla

# Full model check (safety + liveness)
tlc -config BatchScheduler.cfg -workers 4 BatchScheduler.tla

# Or without the wrapper script:
java -cp ~/.local/share/tlaplus/tla2tools.jar tlc2.TLC \
    -config BatchScheduler.cfg -workers 4 BatchScheduler.tla
```

Download `tla2tools.jar` from https://github.com/tlaplus/tlaplus/releases if not installed.
