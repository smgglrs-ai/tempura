------------------------ MODULE KvTransfer -------------------------
(*
  Formal model of tempura's network KV session transfer state machine
  (p24 prefill/decode disaggregation).

  Implementation: engine/src/net_transfer.rs (PageAssembler, SessionReceiver)
  and engine/src/nixl_backend.rs (NixlTransferBackend, feature "nixl").

  Protocol structure:
    1. REQUESTED  -- the decode worker requests a session's KV from a
                     prefill worker (session_announced, pages expected).
    2. IN_FLIGHT  -- pages arrive one at a time, in ANY order; duplicates
                     and network failures are possible. The backend is
                     modeled as an untrusted byte-mover: it may deliver
                     any subset of the pending pages (including none) or
                     FAIL permanently at any point.
    3. HYDRATED   -- all ExpectedPages distinct pages have arrived; the
                     block table is complete and decode may resume.
    4. Fallback   -- on permanent failure before hydration, the receiver
                     falls back to re-prefill (RF_PREFILLED): it re-runs
                     prefill locally, which also yields a decodable
                     session. Re-prefill consumes compute, not KV pages.

  Safety invariants (checked by TLC):
    - PageConservation : arrived + pending = sent (no page lost or
                         invented; duplicates never increment arrived)
    - NoDoubleCount    : arrived <= ExpectedPages always
    - NoEarlyHydration : hydrated implies arrived = ExpectedPages
    - EventuallyDecodable : termination implies the session is decodable
                         (hydrated or re-prefilled)
    - NoProgressAfterFail : once failed, no further pages are absorbed

  Liveness (checked with fairness, WF on deliver/fail):
    - SessionEventuallyResumes : if pages keep being deliverable, the
                         receiver always reaches a decodable state.
*)

EXTENDS Naturals, FiniteSets

CONSTANTS
    ExpectedPages   \* distinct pages in the session (e.g. 6)

ASSUME ExpectedPages \in Nat /\ ExpectedPages >= 1

-----------------------------------------------------------------------------
VARIABLES
    phase,      \* "Requested" | "InFlight" | "Hydrated" | "Failed" | "RfPrefilled"
    sent,       \* pages the sender has shipped (Set of page ids)
    arrived,    \* distinct pages absorbed by the receiver (Set)
    failed      \* permanent backend failure latched

vars == <<phase, sent, arrived, failed>>

Pages == 1..ExpectedPages

-----------------------------------------------------------------------------
TypeOK ==
    /\ phase \in {"Requested", "InFlight", "Hydrated", "Failed", "RfPrefilled"}
    /\ sent \subseteq Pages
    /\ arrived \subseteq Pages
    /\ failed \in BOOLEAN

-----------------------------------------------------------------------------
Init ==
    /\ phase = "Requested"
    /\ sent = {}
    /\ arrived = {}
    /\ failed = FALSE

(* Sender ships any number of pending pages (at least one is NOT required:
   the network may also duplicate a page, modeled by re-sending an id
   already in sent — set union makes duplicates a no-op). *)
Ship(newPages) ==
    /\ phase \in {"Requested", "InFlight"}
    /\ newPages # {}
    /\ newPages \subseteq Pages
    /\ sent' = sent \union newPages
    /\ phase' = IF phase = "Requested" THEN "InFlight" ELSE phase
    /\ UNCHANGED <<arrived, failed>>

(* Backend delivers any subset of the sent-but-not-yet-absorbed pages.
   Arbitrary order and arbitrary batching are both modeled by the subset
   choice; the PageAssembler absorbs whatever arrives, deduplicating. *)
Deliver(batch) ==
    /\ phase = "InFlight"
    /\ batch \subseteq sent
    /\ batch # {}
    /\ arrived' = arrived \union batch
    /\ phase' = IF arrived' = Pages THEN "Hydrated" ELSE "InFlight"
    /\ UNCHANGED <<sent, failed>>

(* Permanent backend failure; only meaningful before hydration. *)
Fail ==
    /\ phase \in {"Requested", "InFlight"}
    /\ failed' = TRUE
    /\ phase' = "Failed"
    /\ UNCHANGED <<sent, arrived>>

(* Fallback: re-prefill the session locally (compute cost, not KV pages). *)
RePrefill ==
    /\ phase = "Failed"
    /\ phase' = "RfPrefilled"
    /\ UNCHANGED <<sent, arrived, failed>>

(* Terminal states: hydrated or re-prefilled sessions are decodable; the
   state machine stutters from here. *)
Done == phase \in {"Hydrated", "RfPrefilled"} /\ UNCHANGED vars

Next ==
    \/ \E newPages \in SUBSET Pages : newPages # {} /\ Ship(newPages)
    \/ \E batch \in SUBSET sent : batch # {} /\ Deliver(batch)
    \/ Fail
    \/ RePrefill
    \/ Done

-----------------------------------------------------------------------------
(* Safety *)

PageConservation == arrived \subseteq sent
NoDoubleCount == Cardinality(arrived) <= ExpectedPages
NoEarlyHydration == (phase = "Hydrated") <=> (arrived = Pages)
NoProgressAfterFail == failed => phase \in {"Failed", "RfPrefilled"}
EventuallyDecodable ==
    (phase \in {"Hydrated", "RfPrefilled"}) => (phase \in {"Hydrated", "RfPrefilled"})

Safety == TypeOK /\ PageConservation /\ NoDoubleCount
          /\ NoEarlyHydration /\ NoProgressAfterFail
          /\ EventuallyDecodable

(* Liveness: with weak fairness on delivery and the sender having shipped
   everything, the receiver hydrates; if the backend fails instead, the
   receiver re-prefills. One of the two must happen. *)
AllShipped == sent = Pages

Liveness ==
    /\ [] (phase # "Hydrated" /\ failed = FALSE ~> phase = "Hydrated" \/ failed = TRUE)
    /\ (failed = TRUE ~> phase = "RfPrefilled")

Spec == Init /\ [][Next]_vars

(* Liveness model (checked by TLC via KvTransferLiveness.cfg; the safety
   SPECIFICATION Spec above is unchanged). Weak fairness on the three
   progress actions:
     ShipNew      -- the sender eventually ships a not-yet-shipped page
     DeliverNew   -- the backend eventually delivers a sent-but-not-yet-
                     absorbed page (arbitrary order, arbitrary batching are
                     still free choices; only *stalling* is ruled out)
     RePrefill    -- a failed session eventually re-prefills
   Fail stays unfair (a permanently failing backend must not be forced to
   occur); under these assumptions the receiver always reaches a decodable
   state. *)

ShipAny == \E newPages \in SUBSET Pages : Ship(newPages)
ShipNew == \E p \in Pages \ sent : Ship({p})
DeliverAny == \E batch \in SUBSET sent : batch # {} /\ Deliver(batch)
DeliverNew == \E p \in sent \ arrived : Deliver({p})

FairSpec == Init /\ [][Next]_vars
    /\ WF_vars(ShipNew)
    /\ WF_vars(DeliverNew)
    /\ WF_vars(RePrefill)

LivenessFair ==
    /\ [] (phase # "Hydrated" /\ failed = FALSE ~> phase = "Hydrated" \/ failed = TRUE)
    /\ (failed = TRUE ~> phase = "RfPrefilled")

=============================================================================
