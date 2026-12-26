#!/usr/bin/env python3
"""#24 pool-half root cause: attribute the pooldbg DANGER events (issue #24).

Replays the `[pool-dbg]` event stream captured by TEMPURA_POOL_DEBUG
(run1.log of the debug battery, `--test-threads 1`) through an exact model
of the three LIFO anchor pools (kernels/src/cutile_{deltanet,qwen4,qsa}.rs)
and, for every DANGER pair:

  * attributes the DOOMED in_use entry -- the take that registered it, its
    provenance (owning fresh anchor vs cycled view), and proof that NO
    put/ret intervened ("no intervening RET", the recorded #24 signature);
  * detects the UNLOGGED stack push -- the pop that returns a ptr the
    logged-put stream never pushed. The only `bufs.push` outside
    put_buf/deepen_pool in the current tree is `norm_z`/`norm_z_sig`'s
    direct push of the recovered non-owning view (cutile_deltanet.rs
    1082-1087 / 1134-1139) -- so each such mismatch is one direct-push
    surfaced;
  * names the FREE: take_buf's replace-insert (`iu.insert`,
    cutile_deltanet.rs:699) drops the still-registered owning anchor --
    HashMap::insert replaces the old value, whose Drop frees the device
    memory mid-flight.

The replay's in_use map is driven ONLY by logged events (takes insert,
puts remove) -- exactly like the real pool -- so the model must reproduce
the real POOLED-IN-FLIGHT / STALE-INSERT verdicts 1:1; any disagreement
is reported as a MODEL-DIVERGENCE (fail-closed: the attribution is only
claimable when the replay validates).

Usage: pooldbg-attribute.py <run.log> [--chains N]
"""

from __future__ import annotations

import argparse
import collections
import re
import sys
from dataclasses import dataclass, field

EVENT_RE = re.compile(
    r"^\[pool-dbg (?P<pool>\w+)\] (?P<rest>.*?) ptr=(?P<ptr>0x[0-9a-f]+) "
    r"n=(?P<n>\d+) at=(?P<at>\S+)\s*$"
)
# The parenthetical suffixes ("put-hit (owner recovered+pooled)" etc.) are
# commentary; the event kind is the text before them.
KIND_RE = re.compile(r"^(?P<kind>.*?)\s*(?:\((?P<paren>.*)\))?$")
TEST_START_RE = re.compile(r"^test (\S+) \.\.\.")

NEXT_POW2_CACHE: dict[int, int] = {}


def next_pow2(n: int) -> int:
    if n not in NEXT_POW2_CACHE:
        p = 1
        while p < n:
            p <<= 1
        NEXT_POW2_CACHE[n] = p
    return NEXT_POW2_CACHE[n]


@dataclass
class Object:
    """One tensor object on the pool's stacks / in_use map."""

    ptr: int
    size: int
    provenance: str  # 'fresh-owner' | 'put-recovered' | 'unlogged-view'
    registered_at: int  # event index of the take that inserted it into in_use
    registered_site: str
    registered_kind: str  # 'fresh' | 'pop'


@dataclass
class PoolReplay:
    name: str
    bufs: dict[int, list[Object]] = field(default_factory=dict)  # class -> stack (top = end)
    in_use: dict[int, Object] = field(default_factory=dict)
    # attribution outputs
    unlogged_pushes: list[dict] = field(default_factory=list)
    frees: list[dict] = field(default_factory=list)
    replay_dangers: list[dict] = field(default_factory=list)
    model_divergences: list[str] = field(default_factory=list)
    last_take_at_939: dict[int, int] = field(default_factory=dict)  # ptr -> event idx of last take@site 939

    def take(self, kind: str, ptr: int, n: int, at: str, idx: int) -> None:
        if kind == "fresh":
            obj = Object(ptr, next_pow2(n), "fresh-owner", idx, at, kind)
        elif kind == "pop":
            cls = next_pow2(n)
            stack = self.bufs.get(cls, [])
            if not stack or stack[-1].ptr != ptr:
                # The real pool popped a ptr our logged-push stream never
                # pushed: one direct-push (norm_z/norm_z_sig) surfaced.
                prev939 = self.last_take_at_939.get(ptr)
                self.unlogged_pushes.append(
                    {
                        "idx": idx,
                        "ptr": ptr,
                        "n": n,
                        "surfaced_at": at,
                        "empty_replay_stack": not stack,
                        "taken_at_939_before": prev939,
                    }
                )
                # The unlogged entry was pushed on TOP of the real stack,
                # so popping it resyncs us: do NOT pop our stack.
                obj = Object(ptr, n, "unlogged-view", idx, at, kind)
            else:
                obj = stack.pop()
        elif kind == "alloc-raw":
            return  # capture-path raw view: never enters in_use, never pooled
        else:
            self.model_divergences.append(f"event {idx}: unknown take kind {kind!r}")
            return

        pooled_in_flight = ptr in self.in_use
        doomed = self.in_use.get(ptr)
        if pooled_in_flight:
            self.replay_dangers.append(
                {
                    "idx": idx,
                    "ptr": ptr,
                    "n": n,
                    "at": at,
                    "kind": "POOLED-IN-FLIGHT",
                    "doomed_registered_at": doomed.registered_at,
                    "doomed_registered_site": doomed.registered_site,
                    "doomed_provenance": doomed.provenance,
                }
            )
            # The replace-insert drops the old value: THE FREE.
            self.frees.append(
                {
                    "idx": idx,
                    "ptr": ptr,
                    "n": n,
                    "freed_at_insert": at,
                    "doomed_registered_at": doomed.registered_at,
                    "doomed_registered_site": doomed.registered_site,
                    "doomed_provenance": doomed.provenance,
                }
            )
            self.replay_dangers.append(
                {
                    "idx": idx,
                    "ptr": ptr,
                    "n": n,
                    "at": at,
                    "kind": "STALE-INSERT",
                    "doomed_registered_at": doomed.registered_at,
                    "doomed_registered_site": doomed.registered_site,
                    "doomed_provenance": doomed.provenance,
                }
            )
        if "939:26" in at:
            self.last_take_at_939[ptr] = idx
        obj.registered_at, obj.registered_site, obj.registered_kind = idx, at, kind
        self.in_use[ptr] = obj

    def put(self, kind: str, ptr: int, n: int, at: str, idx: int) -> None:
        if kind == "put-hit":
            removed = self.in_use.pop(ptr, None)
            if removed is None:
                self.model_divergences.append(
                    f"event {idx}: put-hit at {at} but replay in_use has no {ptr:#x}"
                )
                return
            self.bufs.setdefault(removed.size, []).append(removed)
        elif kind == "put-miss":
            if ptr in self.in_use:
                self.model_divergences.append(
                    f"event {idx}: put-miss at {at} but replay in_use HOLDS {ptr:#x}"
                )
        else:
            self.model_divergences.append(f"event {idx}: unknown put kind {kind!r}")


def parse_event(line: str):
    m = EVENT_RE.match(line)
    if not m:
        return None
    rest = m.group("rest")
    danger = rest.startswith("DANGER ")
    if danger:
        rest = rest[len("DANGER ") :]
    km = KIND_RE.match(rest)
    kind = km.group("kind").strip()
    return {
        "pool": m.group("pool"),
        "danger": danger,
        "kind": kind,
        "ptr": int(m.group("ptr"), 16),
        "n": int(m.group("n")),
        "at": m.group("at"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--chains", type=int, default=4, help="first-DANGER chains to print")
    args = ap.parse_args()

    real_dangers: list[dict] = []
    events: list[dict] = []
    test = "(before first test)"
    test_starts: list[int] = []
    with open(args.log, encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            t = TEST_START_RE.match(line)
            if t:
                test = t.group(1)
                test_starts.append(len(events))
            ev = parse_event(line.rstrip("\n"))
            if not ev:
                continue
            ev["lineno"] = lineno
            ev["test"] = test
            events.append(ev)
            if ev["danger"]:
                real_dangers.append(ev)

    # Serial execution (--test-threads 1): each test's pool instances are
    # independent; replay each (test, pool) from scratch.
    replays: dict[tuple[str, str], PoolReplay] = {}
    for idx, ev in enumerate(events):
        if ev["kind"].startswith("ret_arc"):  # the put that follows is the logged event
            continue
        key = (ev["test"], ev["pool"])
        r = replays.setdefault(key, PoolReplay(ev["pool"]))
        if ev["danger"]:
            continue  # DANGER lines are validation targets, not state transitions
        if ev["kind"] in ("fresh", "pop", "alloc-raw"):
            r.take(ev["kind"], ev["ptr"], ev["n"], ev["at"], idx)
        elif ev["kind"] in ("put-hit", "put-miss"):
            r.put(ev["kind"], ev["ptr"], ev["n"], ev["at"], idx)
        elif ev["kind"] == "deepen-push":
            # deepen_pool pushes a fresh OWNING anchor directly (benign: a
            # fresh allocation has no in_use entry). Logs carry n = class.
            r.bufs.setdefault(ev["n"], []).append(
                Object(ev["ptr"], ev["n"], "deepen-owner", idx, ev["at"], "deepen-push")
            )
        else:
            r.model_divergences.append(f"event {idx}: unhandled kind {ev['kind']!r}")

    # ---- validate the replay against the real DANGER stream ----
    replay_pairs = []
    for (test, pool), r in sorted(replays.items()):
        for d in r.replay_dangers:
            replay_pairs.append((test, pool, d))
    real_pairs = [(e["test"], e["pool"], e) for e in real_dangers]
    matched = 0
    mismatched = []
    for (t, p, d), (rt, rp, re_) in zip(replay_pairs, real_pairs):
        if (
            t == rt
            and p == rp
            and d["ptr"] == re_["ptr"]
            and d["n"] == re_["n"]
            and d["at"] == re_["at"]
            and d["kind"] == re_["kind"]
        ):
            matched += 1
        else:
            mismatched.append((d, re_))
    print(f"real DANGER lines: {len(real_pairs)}  replay DANGER lines: {len(replay_pairs)}")
    print(f"1:1 match: {matched}/{len(real_pairs)}")
    divergences = [d for r in replays.values() for d in r.model_divergences]
    print(f"model divergences: {len(divergences)}")
    for d in divergences[:10]:
        print(f"  MODEL-DIVERGENCE: {d}")
    for d, r_ in mismatched[:10]:
        print(f"  PAIR-MISMATCH: replay={d} real={r_}")
    if matched != len(real_pairs) or divergences or mismatched:
        print("REPLAY DID NOT VALIDATE -- no attribution is claimable (fail closed).")
        return 3

    # ---- aggregate attribution ----
    total_unlogged = sum(len(r.unlogged_pushes) for r in replays.values())
    total_frees = sum(len(r.frees) for r in replays.values())
    fresh_owner_frees = sum(
        1 for r in replays.values() for f in r.frees if f["doomed_provenance"] == "fresh-owner"
    )
    view_frees = total_frees - fresh_owner_frees
    print(f"\n=== attribution (validated replay) ===")
    print(f"unlogged-push surfaces (norm_z/norm_z_sig direct pushes): {total_unlogged}")
    print(
        f"frees at the replace-insert (iu.insert, cutile_deltanet.rs:699): {total_frees} "
        f"(owning fresh anchors dropped: {fresh_owner_frees}; views dropped: {view_frees})"
    )
    by_class = collections.Counter(f["n"] for r in replays.values() for f in r.frees)
    print(f"frees by n: {dict(sorted(by_class.items()))}")
    reg_sites = collections.Counter(
        f["doomed_registered_site"] for r in replays.values() for f in r.frees
    )
    print(f"doomed entries registered at: {dict(reg_sites.most_common())}")
    surf_sites = collections.Counter(
        u["surfaced_at"] for r in replays.values() for u in r.unlogged_pushes
    )
    print(f"direct-push views surfaced at: {dict(surf_sites.most_common())}")
    corroborated = sum(
        1
        for r in replays.values()
        for u in r.unlogged_pushes
        if u["taken_at_939_before"] is not None
    )
    print(
        f"surfaced views with a prior take at cutile_deltanet.rs:939 (recurrent out_t): "
        f"{corroborated}/{total_unlogged}"
    )
    per_test = collections.Counter(
        (t, p) for (t, p), r in replays.items() for _ in r.frees
    )
    print("frees per (test, pool):")
    for (t, p), c in sorted(per_test.items()):
        print(f"  {t} [{p}]: {c}")

    # ---- the canonical chains ----
    print(f"\n=== first {args.chains} free chains (the canonical evidence) ===")
    chains = sorted(
        ((f, t, p) for (t, p), r in replays.items() for f in r.frees),
        key=lambda c: (c[0]["idx"], c[1], c[2]),
    )
    seen_ptrs: set[int] = set()
    printed = 0
    for f, t, p in chains:
        if f["doomed_provenance"] != "fresh-owner" or f["ptr"] in seen_ptrs:
            continue
        seen_ptrs.add(f["ptr"])
        # was there ANY put between registration and the free?
        puts_between = 0
        for ev in events:
            if (
                ev["test"] == t
                and ev["pool"] == p
                and ev["ptr"] == f["ptr"]
                and ev["kind"] in ("put-hit", "put-miss")
                and f["doomed_registered_at"] <= ev["lineno"] <= f["idx"]
            ):
                puts_between += 1
        print(
            f"  ptr={f['ptr']:#x} n={f['n']} [{p}] test={t}\n"
            f"    registered: {f['doomed_registered_site']} (a fresh OWNING anchor)\n"
            f"    puts between registration and the free: {puts_between} "
            f"(0 = the recorded 'no intervening RET')\n"
            f"    freed: take at {f['freed_at_insert']} -- iu.insert replaced in_use, "
            f"dropping the anchor mid-flight"
        )
        printed += 1
        if printed >= args.chains:
            break

    # ---- exonerations (log-wide, all pools) ----
    put_nonview = sum(1 for e in events if "PUT-NONVIEW" in e["kind"])
    drop_loss = sum(1 for e in events if e["kind"].startswith("ret_arc") and "sc=1" not in e["kind"])
    danger_pools = collections.Counter(e["pool"] for e in real_dangers)
    print(f"\n=== exonerations ===")
    print(f"PUT-NONVIEW events (engine ret'd a non-view): {put_nonview}")
    print(f"ret_arc with live clones (sc>1 / DROP-LOSS): {drop_loss}")
    print(f"DANGER events by pool: {dict(danger_pools)} (q4/qsa absent = clean)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
