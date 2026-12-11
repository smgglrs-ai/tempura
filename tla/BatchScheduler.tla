---------------------------- MODULE BatchScheduler ----------------------------
(*
  Formal model of the tempura BatchScheduler (server/src/batch.rs).

  The scheduler manages three queues:
    - pending:   new requests waiting to be admitted (FIFO)
    - preempted: evicted requests waiting for re-admission (higher priority)
    - running:   active sequences holding a KV-cache slot

  Each running sequence holds exactly one CONTIGUOUS page run inside a
  PAGE_COUNT-page universe (the owner function); swapped and queued
  sequences own no pages.  Run lengths are HETEROGENEOUS (SMALL_LEN /
  LARGE_LEN classes, SMALL_RUNS carries the class assignment): the
  2026-12-10 first cut used one uniform length and TLC action coverage
  came back Compact 0:0 -- with uniform runs every fragmentation state
  that blocks admission (no run of need-length) also has no hole that
  fits ANY victim, so compaction was unreachable in the model.  The
  real allocator relocates SMALLER runs into holes; the two-class
  geometry reproduces exactly that.

  Invariants proved:
    KvUsageInvariant    -- kv_slots_used tracks Cardinality(running) exactly
    KvBoundInvariant    -- kv_slots_used never exceeds KV_SLOTS_MAX
    NoDoubleSchedule    -- no request id in both queue/preempted and running
    NoDoubleResident    -- a sequence is running XOR swapped, never both,
                           and never queued while swapped
    CompletedNeverRunning -- completed requests never re-appear in queues
    FailedTerminal      -- failed requests never re-appear anywhere
    PagesWellFormed     -- every running sequence owns EXACTLY one
                           contiguous run of its class length; free pages
                           are owned by nobody; allocated pages are
                           conserved (the class-sum identity forces the
                           runs pairwise disjoint: an overlap would shrink
                           the distinct-page count below the sum)

  Liveness properties:
    AllEventuallyResolved -- with fairness, every enqueued request
                             eventually COMPLETES or FAILS (no hang).
                             The 2026-12-08 extension: the original
                             AllEventuallyComplete assumed an admission
                             path that could always eventually succeed;
                             the honest contract is resolves-never-hangs:
                             FailWaiting models the engine's stall timeout
                             (TEMPURA_ENGINE_STALL_TIMEOUT_SECS), Reject
                             models the un-fittability fast-fail (demand
                             exceeds the pool even when empty).
    SwappedEventuallyResumes -- no starvation of the DRAM tier: every
                             swapped sequence eventually returns to
                             running OR resolves via a clean failure.
                             (2026-12-10 compaction round: SwapIn is now
                             CONTIGUITY-gated, faithful to the
                             implementation; a fragmentation state with
                             no compacting move cannot resume a swapped
                             sequence, so the honest resolution set adds
                             `failed` -- the engine's stall timeout
                             covers swapped ids exactly the same way,
                             server/src/engine_task.rs stalled_ids keys
                             on the request payload, not the state.)

  Implementation divergences documented by earlier rounds
  (2026-12-08d GuideLLM livelocks, fixed in server/src/engine_task.rs):
    1. The original model's KV slots were FUNGIBLE counters.  This
       extension replaces the abstraction with the real structure:
       CONTIGUOUS page runs, so "free pages >= run length" (the count)
       does NOT imply HasRun (an allocation can succeed).  The
       Admit/SwapIn guards are contiguity-gated exactly like the
       implementation's largest-free-run gates.
    2. The model's Admit is ATOMIC (queue -> running, run granted);
       the implementation's admission is two-phase (scheduler admit ->
       engine run allocation) and can fail downstream.  The FailWaiting
       edge bounds the retry (the stall timeout).

  Compaction (2026-12-10, the livelock round's structural follow-up --
  server/src/engine_task.rs try_compaction / engine/src/gpu_page_pool.rs
  plan_compaction):
    - Moves ONE running sequence's run to a free location; running
      sets, kv_slots_used, and every queue are UNCHANGED (no session
      loses tokens, no slot accounting changes -- only the physical
      placement; page conservation is PagesWellFormed).
    - Guarded by the exact deferral signature: a queued, preempted or
      swapped WAITER exists whose run length has no contiguous run,
      while some free pages exist (the 2026-12-08d log shape: "need 320
      pages, 368 free, largest contiguous run 48").
    - Policy: a move must STRICTLY increase LargestFreeRun (the
      implementation's best-coalescing-yield / anti-churn filter --
      strict increase bounds consecutive compactions, so WF(COMPACT)
      restores a serviceable run whenever a compacting move EXISTS at
      all; where none exists, FailWaiting / FailSwapped resolve the
      wait, matching the engine: plan_compaction returns None and the
      deferral/stall path stands).
*)

EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    REQ_IDS,        \* finite set of all possible request ids (e.g. {r1,r2,r3})
    KV_SLOTS_MAX,   \* total KV cache slots available
    MAX_BATCH_SIZE, \* maximum number of concurrently running sequences
    UNFITTABLE,     \* requests whose peak KV-slot demand exceeds the
                    \* whole pool (un-fittable even in an EMPTY pool;
                    \* modeled as a set -- TLC's cfg format cannot
                    \* assign function values)
    PAGE_COUNT,     \* 2026-12-10 extension: total pages in the universe
    SMALL_RUNS,     \* requests whose KV run is the SMALL class
    SMALL_LEN,      \* pages in a SMALL run
    LARGE_LEN       \* pages in a LARGE run

ASSUME KV_SLOTS_MAX \in Nat /\ KV_SLOTS_MAX >= 1
ASSUME MAX_BATCH_SIZE \in Nat /\ MAX_BATCH_SIZE >= 1
ASSUME IsFiniteSet(REQ_IDS) /\ REQ_IDS # {}
ASSUME UNFITTABLE \subseteq REQ_IDS
ASSUME SMALL_LEN \in Nat /\ SMALL_LEN >= 1
ASSUME LARGE_LEN \in Nat /\ LARGE_LEN >= SMALL_LEN
ASSUME SMALL_RUNS \subseteq REQ_IDS
ASSUME PAGE_COUNT \in Nat /\ PAGE_COUNT >= KV_SLOTS_MAX * LARGE_LEN

\* A request's KV run length (page class).
RunLen(r) == IF r \in SMALL_RUNS THEN SMALL_LEN ELSE LARGE_LEN

\* The largest run any request could need.
MaxRunLen == LARGE_LEN

-----------------------------------------------------------------------------
VARIABLES
    queue,         \* Sequence of pending request ids (FIFO; no duplicates)
    preempted,     \* Sequence of preempted request ids (drained before queue)
    running,       \* Set of currently active request ids
    swapped,       \* Set of request ids whose KV is in the DRAM tier
                   \* (p24-kv-swap: state preserved, GPU pages freed)
    completed,     \* Set of finished request ids (absorbing)
    failed,        \* Set of terminally failed request ids (absorbing) --
                   \* the 2026-12-08 extension: the failure path the
                   \* implementation lacked (un-fittable demand, or the
                   \* stall timeout on a waiting/deferred request)
    kv_slots_used, \* Integer count of allocated KV slots (= |running|)
    owner          \* 2026-12-10 extension: owner[p] for p in
                   \* 0..PAGE_COUNT-1 is the running request id holding
                   \* page p, or the sentinel FREE_PAGE when it is free.
                   \* Every running sequence holds exactly one
                   \* contiguous run of RunLen(r) pages
                   \* (PagesWellFormed).

vars == <<queue, preempted, running, swapped, completed, failed, kv_slots_used, owner>>

-----------------------------------------------------------------------------
\* Helper: convert a sequence to a set
SeqToSet(s) == {s[i] : i \in DOMAIN s}

\* True when r appears in sequence s
InSeq(r, s) == \E i \in DOMAIN s : s[i] = r

\* Count of free KV slots
FreeSlots == KV_SLOTS_MAX - kv_slots_used

\* All requests that are "in the system" (not yet completed)
InSystem(r) ==
    \/ InSeq(r, queue)
    \/ InSeq(r, preempted)
    \/ r \in running
    \/ r \in swapped
    \/ r \in failed

-----------------------------------------------------------------------------
\* Page geometry (2026-12-10 extension): the owner function carves the
\* PAGE_COUNT universe into one contiguous run per running sequence.
\* Unowned pages carry the sentinel FREE_PAGE (a string -- TLC's TLA+
\* frontend cannot parse negative integer literals in all positions).

FREE_PAGE == "FREE"

\* The geometry operators are parameterized by the PLACEMENT FUNCTION
\* f (not the bare variable): Compact's guard compares the primed and
\* unprimed largest run, and TLC chokes on priming a CHOOSE-bearing
\* definition (owner' does not flow into it -- "owner is undefined").
\* f-in-parameter form evaluates both directions cleanly.

\* [p, p+n) lies inside the universe and every page of f is free
IsFreeRunIn(f, p, n) ==
    /\ p + n <= PAGE_COUNT
    /\ \A i \in 0..(n-1) : f[p + i] = FREE_PAGE

\* Some contiguous free run of n pages exists -- what an allocation
\* (admit / swap-in / growth) actually needs.  HasRunIn(f, n) can be
\* FALSE while enough TOTAL free pages exist: the fragmentation
\* signature the 2026-12-08d livelocks logged ("need 320, 368 free").
HasRunIn(f, n) ==
    /\ n <= PAGE_COUNT
    /\ \E p \in 0..(PAGE_COUNT - n) : IsFreeRunIn(f, p, n)

\* The largest contiguous free run in placement f (deterministic:
\* exactly one n satisfies the conjunct for any f).
LargestRunIn(f) ==
    CHOOSE n \in 0..PAGE_COUNT : HasRunIn(f, n) /\ ~HasRunIn(f, n + 1)

FreePage(p) == owner[p] = FREE_PAGE

IsFreeRun(p, n) == IsFreeRunIn(owner, p, n)

HasRun(n) == HasRunIn(owner, n)

LargestFreeRun == LargestRunIn(owner)

\* Pages owned by r
Owns(r) == {p \in 0..(PAGE_COUNT-1) : owner[p] = r}

AllocatedPages == Cardinality({p \in 0..(PAGE_COUNT-1) : owner[p] # FREE_PAGE})

\* The unique base page of r's run (PagesWellFormed guarantees it)
RunStart(r) ==
    CHOOSE p \in 0..(PAGE_COUNT - RunLen(r)) :
        \A i \in 0..(RunLen(r)-1) : owner[p + i] = r

\* owner' when r takes the fresh run at [p, p+RunLen(r))
GiveRun(r, p) ==
    [q \in 0..(PAGE_COUNT-1) |->
        IF q \in {p + i : i \in 0..(RunLen(r)-1)} THEN r ELSE owner[q]]

\* owner' when r's pages are all returned to the free universe
TakeRun(r) ==
    [q \in 0..(PAGE_COUNT-1) |-> IF owner[q] = r THEN FREE_PAGE ELSE owner[q]]

\* owner' when r relocates from base b to base p (compaction: the
\* target pages were free, the source pages become free -- exactly
\* RunLen(r) pages move, none are created or destroyed)
MoveRun(r, b, p) ==
    [q \in 0..(PAGE_COUNT-1) |->
        IF q \in {b + i : i \in 0..(RunLen(r)-1)} THEN FREE_PAGE
        ELSE IF q \in {p + i : i \in 0..(RunLen(r)-1)} THEN r
        ELSE owner[q]]

-----------------------------------------------------------------------------
TypeOK ==
    /\ queue      \in Seq(REQ_IDS)
    /\ preempted  \in Seq(REQ_IDS)
    /\ running    \subseteq REQ_IDS
    /\ swapped    \subseteq REQ_IDS
    /\ completed  \subseteq REQ_IDS
    /\ failed     \subseteq REQ_IDS
    /\ kv_slots_used \in 0..KV_SLOTS_MAX
    /\ owner      \in [0..(PAGE_COUNT-1) -> REQ_IDS \cup {FREE_PAGE}]

-----------------------------------------------------------------------------
\* Safety invariants

KvUsageInvariant ==
    kv_slots_used = Cardinality(running)

KvBoundInvariant ==
    kv_slots_used <= KV_SLOTS_MAX

NoDoubleSchedule ==
    /\ SeqToSet(queue) \cap running = {}
    /\ SeqToSet(preempted) \cap running = {}
    /\ SeqToSet(queue) \cap SeqToSet(preempted) = {}

\* p24-kv-swap: a sequence is GPU-resident (running) XOR swapped to DRAM,
\* never both, never in a queue while swapped, and completed sequences
\* never reappear anywhere.
NoDoubleResident ==
    /\ running \cap swapped = {}
    /\ SeqToSet(queue) \cap swapped = {}
    /\ SeqToSet(preempted) \cap swapped = {}

SwapDisjointCompleted ==
    swapped \cap completed = {}

CompletedNeverRunning ==
    /\ running \cap completed = {}
    /\ SeqToSet(queue) \cap completed = {}
    /\ SeqToSet(preempted) \cap completed = {}

\* Failed requests are terminal: they never reappear in any queue or
\* state (the HTTP layer answered them with an error; re-submission is
\* a NEW request id).
FailedTerminal ==
    /\ failed \cap completed = {}
    /\ running \cap failed = {}
    /\ swapped \cap failed = {}
    /\ SeqToSet(queue) \cap failed = {}
    /\ SeqToSet(preempted) \cap failed = {}

BatchSizeBound ==
    Cardinality(running) <= MAX_BATCH_SIZE

\* Page conservation + no double-allocation + no session loses pages:
\* every running sequence owns EXACTLY one contiguous run of its class
\* length, only running sequences own pages, and the allocated total is
\* the sum of the class lengths (TLC-expressible integer arithmetic --
\* the cardinality identity forces pairwise-disjoint runs: an overlap
\* would shrink the distinct-page count below the sum).
PagesWellFormed ==
    /\ AllocatedPages =
           Cardinality(running \cap SMALL_RUNS) * SMALL_LEN
           + (Cardinality(running) - Cardinality(running \cap SMALL_RUNS))
             * LARGE_LEN
    /\ \A r \in running :
           Owns(r) = {RunStart(r) + i : i \in 0..(RunLen(r)-1)}
    /\ \A p \in 0..(PAGE_COUNT-1) : owner[p] # FREE_PAGE => owner[p] \in running

\* Conjunction of all safety properties (checked by TLC as INVARIANT)
Safety ==
    /\ TypeOK
    /\ KvUsageInvariant
    /\ KvBoundInvariant
    /\ NoDoubleSchedule
    /\ NoDoubleResident
    /\ SwapDisjointCompleted
    /\ CompletedNeverRunning
    /\ FailedTerminal
    /\ BatchSizeBound
    /\ PagesWellFormed

-----------------------------------------------------------------------------
\* Initial state: empty scheduler, whole page universe free

Init ==
    /\ queue         = <<>>
    /\ preempted     = <<>>
    /\ running       = {}
    /\ swapped       = {}
    /\ completed     = {}
    /\ failed        = {}
    /\ kv_slots_used = 0
    /\ owner         = [p \in 0..(PAGE_COUNT-1) |-> FREE_PAGE]

-----------------------------------------------------------------------------
\* Actions

(*
  Enqueue: a new request arrives and joins the tail of pending.
  A request can only be enqueued if it has never been in the system
  (not running, not completed, not already queued or preempted).
*)
Enqueue(r) ==
    /\ r \in REQ_IDS
    /\ ~InSystem(r)
    /\ r \notin completed
    /\ queue' = Append(queue, r)
    /\ UNCHANGED <<preempted, running, swapped, completed, failed, kv_slots_used, owner>>

(*
  Admit: move the head of preempted (if non-empty) or queue into running,
  provided a KV slot is free, the batch is not full, AND a CONTIGUOUS
  free run of THE REQUEST'S class length exists (the contiguity gate:
  free-page count alone does not imply an allocation can succeed -- the
  2026-12-08d admission-requeue storm; a blocked admit with sufficient
  total pages is exactly the deferral signature that triggers
  compaction).

  Models admit_new_requests: preempted is drained before pending.
  Swapped sequences take precedence over NEW admissions -- the guard
  keeps the starvation-freedom proof below honest.
*)
AdmitFromPreempted ==
    /\ preempted # <<>>
    /\ Cardinality(running) < MAX_BATCH_SIZE
    /\ FreeSlots > 0
    /\ swapped = {}
    /\ LET r == Head(preempted)
       IN /\ HasRun(RunLen(r))
          /\ \E p \in 0..(PAGE_COUNT - RunLen(r)) :
               IsFreeRun(p, RunLen(r))
               /\ running'       = running \cup {r}
               /\ preempted'     = Tail(preempted)
               /\ kv_slots_used' = kv_slots_used + 1
               /\ owner'         = GiveRun(r, p)
          /\ UNCHANGED <<queue, swapped, completed, failed>>

AdmitFromQueue ==
    /\ preempted = <<>>
    /\ queue # <<>>
    /\ Cardinality(running) < MAX_BATCH_SIZE
    /\ FreeSlots > 0
    /\ swapped = {}
    /\ LET r == Head(queue)
       IN /\ HasRun(RunLen(r))
          /\ \E p \in 0..(PAGE_COUNT - RunLen(r)) :
               IsFreeRun(p, RunLen(r))
               /\ running'       = running \cup {r}
               /\ queue'         = Tail(queue)
               /\ kv_slots_used' = kv_slots_used + 1
               /\ owner'         = GiveRun(r, p)
          /\ UNCHANGED <<preempted, swapped, completed, failed>>

Admit == AdmitFromPreempted \/ AdmitFromQueue

(*
  Preempt: evict one running sequence back to the front of preempted.
  Models preempt_lowest_priority in admit_new_requests.
  The victim's pages return to the free universe.
*)
Preempt ==
    /\ running # {}
    /\ FreeSlots = 0
    /\ Cardinality(running) < MAX_BATCH_SIZE
    /\ (queue # <<>> \/ preempted # <<>> \/ swapped # {})
    /\ \E r \in running :
           /\ running'       = running \ {r}
           /\ preempted'     = <<r>> \o preempted
           /\ kv_slots_used' = kv_slots_used - 1
           /\ owner'         = TakeRun(r)
           /\ UNCHANGED <<queue, swapped, completed, failed>>

(*
  Complete: a running request finishes successfully.
  Its pages are freed and it moves to completed (absorbing set).
*)
Complete ==
    /\ running # {}
    /\ \E r \in running :
           /\ running'       = running \ {r}
           /\ completed'     = completed \cup {r}
           /\ kv_slots_used' = kv_slots_used - 1
           /\ owner'         = TakeRun(r)
           /\ UNCHANGED <<queue, preempted, swapped, failed>>

(*
  SwapOut (p24-kv-swap): move a running sequence's KV to the DRAM tier
  and free its GPU pages.  UNLIKE Preempt, the sequence keeps all state
  (tokens, position) -- resuming needs swap_in, no recompute.  Models
  the scheduler-driven eviction on pool exhaustion (LRU/priority victim
  selection in batch.rs; the model abstracts WHICH victim).
*)
SwapOut ==
    /\ running # {}
    /\ \E r \in running :
           /\ running'       = running \ {r}
           /\ swapped'       = swapped \cup {r}
           /\ kv_slots_used' = kv_slots_used - 1
           /\ owner'         = TakeRun(r)
           /\ UNCHANGED <<queue, preempted, completed, failed>>

(*
  SwapIn: resume a swapped sequence into a free CONTIGUOUS run of its
  class length.  The contiguity gate is the 2026-12-10 change: the
  implementation's swap-in allocates a contiguous page run, so the
  count-based "slot free" guard the original model used can hold while
  the resume is impossible (fragmentation).  Compaction (below) is the
  restoration mechanism; where no compacting move exists the stall
  timeout resolves the swapped sequence (FailSwapped).
*)
SwapIn ==
    /\ swapped # {}
    /\ Cardinality(running) < MAX_BATCH_SIZE
    /\ FreeSlots > 0
    /\ \E r \in swapped :
           /\ HasRun(RunLen(r))
           /\ \E p \in 0..(PAGE_COUNT - RunLen(r)) :
               IsFreeRun(p, RunLen(r))
               /\ running'       = running \cup {r}
               /\ swapped'       = swapped \ {r}
               /\ kv_slots_used' = kv_slots_used + 1
               /\ owner'         = GiveRun(r, p)
           /\ UNCHANGED <<queue, preempted, completed, failed>>

(*
  COMPACT (2026-12-10 extension, the livelock round's structural
  follow-up): relocate ONE running sequence's contiguous run to a
  free location, coalescing free space -- no eviction, no state loss,
  the request keeps running from its (moved) pages.

  Guards (the implementation's trigger policy, abstracted):
    - a queued, preempted, or swapped WAITER exists whose run length
      has NO contiguous run (the deferral signature -- free pages may
      well suffice by count);
    - the move strictly increases LargestFreeRun: the
      best-coalescing-yield filter.  A non-improving move is pure
      churn, and strict increase bounds consecutive compactions, so
      WF(COMPACT) eventually restores a serviceable run -- and with it
      Admit/SwapIn enabledness -- whenever a compacting move EXISTS
      at all.

  Invariants carried by PagesWellFormed: page conservation (exactly
  RunLen(r) pages move, none created/destroyed), no session loses
  tokens (running/queues/slot counts UNCHANGED, the run stays whole),
  no double-allocation (the target was free, becomes owned; the
  source was owned, becomes free).
*)
\* The CANDIDATE placement after moving r from b to p is computable
\* in the CURRENT state (the move is deterministic given (r, p)) -- so
\* the strict-improvement guard never needs a primed value as a
\* parameter (TLC cannot pass owner' to an operator; found the hard
\* way, "owner is either undefined or not an operator").
Compact(r, p) ==
    /\ r \in running
    /\ IsFreeRun(p, RunLen(r))
    /\ LET b == RunStart(r)
       IN /\ p # b
          /\ LargestRunIn(MoveRun(r, b, p)) > LargestRunIn(owner)
          /\ owner' = MoveRun(r, b, p)
          /\ UNCHANGED <<queue, preempted, running, swapped, completed,
                          failed, kv_slots_used>>

\* Somebody waiting whose run length has no contiguous run (the
\* two-class generalization of the uniform model's ~HasRun(PAGE_RUN)):
\* the exact deferral signature the engine logs.
WaiterBlockedByFragmentation ==
    \E w \in (SeqToSet(queue) \cup SeqToSet(preempted) \cup swapped) :
        ~HasRun(RunLen(w))

CompactAction ==
    /\ WaiterBlockedByFragmentation
    /\ \E r \in running, p \in 0..(PAGE_COUNT - MaxRunLen) : Compact(r, p)

(*
  Reject (2026-12-08 extension): a WAITING request whose peak demand
  exceeds the whole pool can never be admitted, even with every other
  sequence evicted and the pool fully coalesced.  It fails NOW with a
  clean error instead of being deferred forever (the swap-thrash
  livelock's terminal state: "no eviction candidate" with zero
  progress, requests hanging without erroring).
*)
Fittable(r) == r \notin UNFITTABLE

RemoveFromSeq(r, s) == SelectSeq(s, LAMBDA x : x # r)

Reject(r) ==
    /\ ~Fittable(r)
    /\ (InSeq(r, queue) \/ InSeq(r, preempted))
    /\ queue'     = RemoveFromSeq(r, queue)
    /\ preempted' = RemoveFromSeq(r, preempted)
    /\ failed'    = failed \cup {r}
    /\ UNCHANGED <<running, swapped, completed, kv_slots_used, owner>>

(*
  FailWaiting (2026-12-08 extension): a waiting request whose
  admission is currently blocked (pool saturated, batch full, the
  swapped-first guard holding, or -- 2026-12-10 -- fragmentation with
  no compacting move for its class) may FAIL after waiting too long:
  the engine's stall timeout (TEMPURA_ENGINE_STALL_TIMEOUT_SECS).
  This edge is what makes the resolves-never-hangs contract true in
  the real system: the implementation's admission is two-phase and
  CAN fail downstream.  Without a bound, a saturated pool
  admit/requeue-spins forever meeting WF(Admit) in letter while
  making zero progress (the 3.1M-line requeue storm).
*)
AdmissionBlocked(r) ==
    \/ Cardinality(running) >= MAX_BATCH_SIZE
    \/ FreeSlots = 0
    \/ swapped # {}
    \/ ~HasRun(RunLen(r))

FailWaiting(r) ==
    /\ Fittable(r)
    /\ (InSeq(r, queue) \/ InSeq(r, preempted))
    /\ AdmissionBlocked(r)
    /\ queue'     = RemoveFromSeq(r, queue)
    /\ preempted' = RemoveFromSeq(r, preempted)
    /\ failed'    = failed \cup {r}
    /\ UNCHANGED <<running, swapped, completed, kv_slots_used, owner>>

(*
  FailSwapped (2026-12-10 extension): the swapped-sequence arm of the
  stall timeout.  The original model's SwapIn was count-gated and
  unconditionally enabled with a free slot, so a swapped sequence
  could be resumed by fairness alone.  With the contiguity gate a
  fragmentation state can hold a swapped sequence out FOREVER (no
  compacting move exists) -- the implementation resolves this with
  the SAME stall timeout that covers queued requests (a swapped
  request's progress marker stopped moving when it was swapped out),
  and the model must say so or SwappedEventuallyResumes is false.
*)
SwapInEnabled(r) ==
    /\ Cardinality(running) < MAX_BATCH_SIZE
    /\ FreeSlots > 0
    /\ HasRun(RunLen(r))

FailSwapped(r) ==
    /\ r \in swapped
    /\ ~SwapInEnabled(r)
    \* The action: r fails out of the swapped tier.
    /\ swapped' = swapped \ {r}
    /\ failed'  = failed \cup {r}
    /\ UNCHANGED <<queue, preempted, running, completed, kv_slots_used, owner>>

FailWaitingAction == \E r \in REQ_IDS : FailWaiting(r)
FailSwappedAction == \E r \in REQ_IDS : FailSwapped(r)
RejectAction == \E r \in REQ_IDS : Reject(r)

-----------------------------------------------------------------------------
\* Terminal state: all requests completed, scheduler is idle.
\* This stuttering action prevents TLC from reporting deadlock when the
\* system has legitimately finished processing all requests.
Done ==
    /\ completed \cup failed = REQ_IDS
    /\ queue = <<>>
    /\ preempted = <<>>
    /\ running = {}
    /\ swapped = {}
    /\ UNCHANGED vars

Next ==
    \/ \E r \in REQ_IDS : Enqueue(r)
    \/ Admit
    \/ Preempt
    \/ Complete
    \/ SwapOut
    \/ SwapIn
    \/ CompactAction
    \/ FailWaitingAction
    \/ FailSwappedAction
    \/ RejectAction
    \/ Done

\* Fairness: Admit and SwapIn must eventually fire when continuously
\* enabled.  Complete uses STRONG fairness: the abstract model permits a
\* swap thrash cycle (SwapOut(r) -> SwapIn(r) -> SwapOut(r) ...) in which
\* Complete is enabled only every other state, so weak fairness cannot
\* break it.  Strong fairness models the implementation's guarantee that
\* a resumed sequence always gets to step before any re-eviction (the
\* scheduler's `exclude` set protects the sequences whose growth caused
\* the exhaustion, and swap-in only fires for a sequence about to step).
\* COMPACT (2026-12-10): weak fairness -- it is enabled exactly on the
\* deferral signature with a strictly-coalescing move available, and
\* each firing strictly increases LargestFreeRun (a bounded measure),
\* so it cannot spin: it either restores Admit/SwapIn enabledness or
\* disables itself (no improving move left).
Fairness ==
    /\ WF_vars(Admit)
    /\ SF_vars(Complete)
    /\ WF_vars(SwapIn)
    /\ WF_vars(CompactAction)
    /\ WF_vars(FailWaitingAction)
    /\ WF_vars(FailSwappedAction)
    /\ WF_vars(RejectAction)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
\* Liveness property

(*
  Every request that enters the system eventually RESOLVES: completes
  or fails cleanly.  (2026-12-08: the original AllEventuallyComplete --
  completes only -- assumed admission could always eventually succeed.
  The implementation's contiguous page-run pool invalidated that
  assumption; the honest contract adds the failure edges: WF(Admit)
  admits when possible, WF(CompactAction) unblocks fragmentation that
  a move can fix, WF(FailWaitingAction) bounds the wait otherwise,
  and un-fittable requests are rejected immediately.)

  Checked by TLC as PROPERTY AllEventuallyResolved.
*)
AllEventuallyResolved ==
    \A r \in REQ_IDS :
        (InSeq(r, queue) \/ InSeq(r, preempted) \/ r \in running \/ r \in swapped)
            ~> (r \in completed \/ r \in failed)

(*
  p24-kv-swap liveness: every swapped sequence eventually resumes on
  the GPU or fails cleanly (no starvation of the DRAM tier).  Before
  the 2026-12-10 contiguity gate this was completes-or-resumes only:
  SwapIn was enabled whenever a slot was free.  Now a fragmentation
  state with no compacting move can hold a swapped sequence out
  indefinitely, and the honest resolution set adds `failed` -- the
  stall timeout treating a swapped request like any stalled one
  (server/src/engine_task.rs: stalled_ids keys on the request payload,
  not the scheduler state).
*)
SwappedEventuallyResumes ==
    \A r \in REQ_IDS :
        (r \in swapped) ~> (r \in running \/ r \in completed \/ r \in failed)

=============================================================================
