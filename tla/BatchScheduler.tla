---------------------------- MODULE BatchScheduler ----------------------------
(*
  Formal model of the tempura BatchScheduler (server/src/batch.rs).

  The scheduler manages three queues:
    - pending:   new requests waiting to be admitted (FIFO)
    - preempted: evicted requests waiting for re-admission (higher priority)
    - running:   active sequences holding a KV-cache slot

  Each running sequence holds exactly one KV slot.
  Preempted requests are retried before pending ones (they drain first).
  Swapped sequences (p24-kv-swap) hold their state in the DRAM tier with
  their GPU pages freed; they resume via swap-in BEFORE any new admission
  (swapped > preempted > pending).

  Invariants proved:
    KvUsageInvariant    -- kv_slots_used tracks Cardinality(running) exactly
    KvBoundInvariant    -- kv_slots_used never exceeds KV_SLOTS_MAX
    NoDoubleSchedule    -- no request id in both queue/preempted and running
    NoDoubleResident    -- a sequence is running XOR swapped, never both,
                           and never queued while swapped
    CompletedNeverRunning -- completed requests never re-appear in queues
    FailedTerminal      -- failed requests never re-appear anywhere

  Liveness properties:
    AllEventuallyResolved -- with fairness, every enqueued request
                            eventually COMPLETES or FAILS (no hang).
                            The 2026-12-08 extension: the original
                            AllEventuallyComplete assumed an admission
                            path that could always eventually succeed;
                            the implementation's KV pool is a CONTIGUOUS
                            page-run allocator with growth headroom, so
                            a waiting request can be permanently
                            un-admittable (demand > the whole pool, or
                            saturation thrash).  The honest contract is
                            resolves-never-hangs: the FailWaiting edge
                            models the engine's stall timeout
                            (TEMPURA_ENGINE_STALL_TIMEOUT_SECS), Reject
                            models the un-fittability fast-fail (demand
                            exceeds the pool even when empty).
    SwappedEventuallyResumes -- no starvation of the DRAM tier: every swapped
                            sequence eventually returns to running

  Implementation divergences this extension documents (2026-12-08d
  GuideLLM livelocks, fixed in server/src/engine_task.rs):
    1. The model's KV slots are FUNGIBLE counters; the implementation
       allocates CONTIGUOUS page runs with a 2x growth headroom, so
       "FreeSlots > 0" does not imply an allocation can succeed.  The
       fix makes every pool-pressure gate contiguity-aware
       (largest_free_run) and the growth headroom best-effort (exact-
       need fallback), restoring fungibility where it is relied on.
    2. The model's Admit is ATOMIC (queue -> running, slot granted);
       the implementation's admission is two-phase (scheduler admit ->
       engine run allocation) and can fail downstream, which the model
       had no edge for.  The fix bounds the retry (stall timeout ->
       FailWaiting) so the WF(Admit) obligation cannot be met by a
       busy-loop that admits-and-requeues forever.
    3. The model guards Admit with swapped = {} (swapped-first); the
       implementation now enforces the same guard.
*)

EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    REQ_IDS,        \* finite set of all possible request ids (e.g. {r1,r2,r3})
    KV_SLOTS_MAX,   \* total KV cache slots available
    MAX_BATCH_SIZE, \* maximum number of concurrently running sequences
    UNFITTABLE      \* requests whose peak KV-slot demand exceeds the
                    \* whole pool (un-fittable even in an EMPTY pool;
                    \* modeled as a set -- TLC's cfg format cannot
                    \* assign function values)

ASSUME KV_SLOTS_MAX \in Nat /\ KV_SLOTS_MAX >= 1
ASSUME MAX_BATCH_SIZE \in Nat /\ MAX_BATCH_SIZE >= 1
ASSUME IsFiniteSet(REQ_IDS) /\ REQ_IDS # {}
ASSUME UNFITTABLE \subseteq REQ_IDS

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
                   \* stall timeout on a waiting request)
    kv_slots_used  \* Integer count of allocated KV slots (= |running|)

vars == <<queue, preempted, running, swapped, completed, failed, kv_slots_used>>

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
TypeOK ==
    /\ queue      \in Seq(REQ_IDS)
    /\ preempted  \in Seq(REQ_IDS)
    /\ running    \subseteq REQ_IDS
    /\ swapped    \subseteq REQ_IDS
    /\ completed  \subseteq REQ_IDS
    /\ failed     \subseteq REQ_IDS
    /\ kv_slots_used \in 0..KV_SLOTS_MAX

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

-----------------------------------------------------------------------------
\* Initial state: empty scheduler

Init ==
    /\ queue         = <<>>
    /\ preempted     = <<>>
    /\ running       = {}
    /\ swapped       = {}
    /\ completed     = {}
    /\ failed        = {}
    /\ kv_slots_used = 0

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
    /\ UNCHANGED <<preempted, running, swapped, completed, failed, kv_slots_used>>

(*
  Admit: move the head of preempted (if non-empty) or queue into running,
  provided a KV slot is free and the batch is not full.

  Models admit_new_requests: preempted is drained before pending.
  Swapped sequences take precedence over NEW admissions (the engine
  resumes them before building each batch) -- the guard keeps the
  starvation-freedom proof below honest.
*)
AdmitFromPreempted ==
    /\ preempted # <<>>
    /\ Cardinality(running) < MAX_BATCH_SIZE
    /\ FreeSlots > 0
    /\ swapped = {}
    /\ LET r == Head(preempted)
       IN /\ running'       = running \cup {r}
          /\ preempted'     = Tail(preempted)
          /\ kv_slots_used' = kv_slots_used + 1
          /\ UNCHANGED <<queue, swapped, completed, failed>>

AdmitFromQueue ==
    /\ preempted = <<>>
    /\ queue # <<>>
    /\ Cardinality(running) < MAX_BATCH_SIZE
    /\ FreeSlots > 0
    /\ swapped = {}
    /\ LET r == Head(queue)
       IN /\ running'       = running \cup {r}
          /\ queue'         = Tail(queue)
          /\ kv_slots_used' = kv_slots_used + 1
          /\ UNCHANGED <<preempted, swapped, completed, failed>>

Admit == AdmitFromPreempted \/ AdmitFromQueue

(*
  Preempt: evict one running sequence back to the front of preempted.
  Models preempt_lowest_priority in admit_new_requests: preemption is only
  triggered when ALL KV slots are occupied but a waiting request still needs
  to be admitted (i.e. batch is not yet full).
  Guards:
    - FreeSlots = 0          -- no slot available for the incoming request
    - running non-empty      -- something to evict
    - batch not full         -- there is still capacity for one more sequence
    - something is waiting   -- a request actually needs the freed slot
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
           /\ UNCHANGED <<queue, swapped, completed, failed>>

(*
  Complete: a running request finishes successfully.
  Its slot is freed and it moves to completed (absorbing set).
*)
Complete ==
    /\ running # {}
    /\ \E r \in running :
           /\ running'       = running \ {r}
           /\ completed'     = completed \cup {r}
           /\ kv_slots_used' = kv_slots_used - 1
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
           /\ UNCHANGED <<queue, preempted, completed, failed>>

(*
  SwapIn: resume a swapped sequence into a free GPU slot.  Enabled
  whenever a slot is free; weak fairness on SwapIn + the swapped-first
  admission guard gives starvation-freedom (SwappedEventuallyResumes).
*)
SwapIn ==
    /\ swapped # {}
    /\ Cardinality(running) < MAX_BATCH_SIZE
    /\ FreeSlots > 0
    /\ \E r \in swapped :
           /\ running'       = running \cup {r}
           /\ swapped'       = swapped \ {r}
           /\ kv_slots_used' = kv_slots_used + 1
           /\ UNCHANGED <<queue, preempted, completed, failed>>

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
    /\ UNCHANGED <<running, swapped, completed, kv_slots_used>>

(*
  FailWaiting (2026-12-08 extension): a waiting request whose
  admission is currently blocked (pool saturated, batch full, or the
  swapped-first guard holding) may FAIL after waiting too long -- the
  engine's stall timeout (TEMPURA_ENGINE_STALL_TIMEOUT_SECS).  This
  edge is what makes the resolves-never-hangs contract true in the
  real system: the implementation's admission is two-phase (scheduler
  admit, then the engine's contiguous run allocation) and CAN fail
  downstream, where the model's atomic Admit cannot.  Without a bound,
  a saturated pool admit/requeue-spins forever meeting WF(Admit) in
  letter while making zero progress (the 3.1M-line requeue storm).
*)
AdmissionBlocked ==
    \/ Cardinality(running) >= MAX_BATCH_SIZE
    \/ FreeSlots = 0
    \/ swapped # {}

FailWaiting(r) ==
    /\ Fittable(r)
    /\ (InSeq(r, queue) \/ InSeq(r, preempted))
    /\ AdmissionBlocked
    /\ queue'     = RemoveFromSeq(r, queue)
    /\ preempted' = RemoveFromSeq(r, preempted)
    /\ failed'    = failed \cup {r}
    /\ UNCHANGED <<running, swapped, completed, kv_slots_used>>

FailWaitingAction == \E r \in REQ_IDS : FailWaiting(r)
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
    \/ FailWaitingAction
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
Fairness ==
    /\ WF_vars(Admit)
    /\ SF_vars(Complete)
    /\ WF_vars(SwapIn)
    /\ WF_vars(FailWaitingAction)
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
  admits when possible, WF(FailWaitingAction) bounds the wait
  otherwise, and un-fittable requests are rejected immediately.)

  Checked by TLC as PROPERTY AllEventuallyResolved.
*)
AllEventuallyResolved ==
    \A r \in REQ_IDS :
        (InSeq(r, queue) \/ InSeq(r, preempted) \/ r \in running \/ r \in swapped)
            ~> (r \in completed \/ r \in failed)

(*
  p24-kv-swap liveness: every swapped sequence eventually resumes on the
  GPU (no starvation of the DRAM tier).  Holds because WF(SwapIn) fires
  as soon as a slot is free, WF(Complete) eventually frees slots, and
  both Admit actions yield to swapped sequences (the swapped = {} guard).
*)
SwappedEventuallyResumes ==
    \A r \in REQ_IDS :
        (r \in swapped) ~> (r \in running \/ r \in completed)

=============================================================================
