# Verification debt backlog

Tracked deferred proofs (policy 2026-12-23 — see AGENTS.md "Formal
Verification"). A debt entry is a first-class deliverable, never a silent
skip: dedicated batch proof rounds (Kani on fishtank, ALWAYS under the
memory cap + timeout) burn this file down.

## Entry format

- **WHAT** the uncovered property is
- **WHY** deferred (which tier the change landed at)
- **HOLDING GATE** — the cheapest check keeping it safe today
- **TRIGGER** — what upgrades it (touch by a Tier-0 structure, a batch
  proof round, a CI harness-count delta)
- **ADDED** — date + round/branch

## Open entries

(none yet. Pre-2026-12-23 "recorded follow-up" verification gaps migrate
here on first touch — cite the AGENTS.md / status entry that recorded the
gap when migrating. Retroactive enumeration of all such gaps is itself a
backlog item: the bulk audit happens in the first dedicated batch round.)

## Closed

(migrate entries here with the closing round/date)
