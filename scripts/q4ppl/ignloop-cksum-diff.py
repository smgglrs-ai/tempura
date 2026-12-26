#!/usr/bin/env python3
"""ignition-loop close-out (#23 follow-up, Arm 2): the per-replay
checksum discriminator's differ.

Parses the `[q4-cksum] rep=<r> pt=<phase> nm=<name> ptr=<hex> n=<elems>
ck=<hash>` streams emitted by TEMPURA_Q4_REPLAY_CKSUM=1 from a CLEAN
run and a qsa-POISON run, aligns them (rep, pt, nm), and reports:
  - the FIRST divergent buffer in phase order (the captured-read
    site's output; `take:` names carry the take call site),
  - every divergent buffer grouped by phase (the propagation chain),
  - take-site summary lines for capture-window takes (the baked set).
FAILS CLOSED: alignment mismatches are reported as such, never
smoothed over.
"""
import re
import sys
from collections import defaultdict

LINE = re.compile(
    r"\[q4-cksum\] cap=(\d+) rep=(\d+) pt=(\S+) nm=(\S+) ptr=([0-9a-f]+) n=(\d+) ck=([0-9a-f]+)"
)

# phase order for "first divergence" reporting
PHASES = ["captured", "pre", "seg0", "seg1", "seg2", "seg3", "end"]

# take-site legend (kernels/src/cutile_qsa.rs @ ignition-loop-closeout):
# the #[track_caller] site line -> the wrapper that owns it
TAKE_SITES = {
    556: "head_rmsnorm",
    599: "imrope",
    687: "pool_scores",
    731: "pool_scores_cap",
    870: "gather_attn(out)",
    871: "gather_attn(pacc)",
    872: "gather_attn(pm)",
    873: "gather_attn(pl)",
}


def legend(name):
    if not name.startswith("take:"):
        return ""
    try:
        line = int(name.split(":")[3])
    except (IndexError, ValueError):
        return ""
    w = TAKE_SITES.get(line)
    return f"  [site: {w}]" if w else ""


def parse(path):
    out = {}
    counts = defaultdict(int)
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if not m:
            continue
        cap, rep, pt, nm, ptr, n, ck = m.groups()
        key = (int(cap), int(rep), pt, nm)
        if key in out and out[key] != (ptr, int(n), ck):
            print(f"ALIGNMENT WARNING {path}: {key} seen twice with different content")
        out[key] = (ptr, int(n), ck)
        counts[pt] += 1
    return out, counts


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    a, ca = parse(sys.argv[1])
    b, cb = parse(sys.argv[2])
    print(f"clean: {len(a)} checksum lines  phases={dict(ca)}")
    print(f"poison: {len(b)} checksum lines  phases={dict(cb)}")
    if set(a) != set(b):
        only_a = set(a) - set(b)
        only_b = set(b) - set(a)
        print(f"ALIGNMENT MISMATCH: {len(only_a)} keys only in clean, {len(only_b)} only in poison")
        for k in sorted(only_a)[:5]:
            print(f"  clean-only: {k}")
        for k in sorted(only_b)[:5]:
            print(f"  poison-only: {k}")

    diffs = []
    for key in sorted(set(a) & set(b), key=lambda k: (k[0], PHASES.index(k[1]) if k[1] in PHASES else 99, k[2])):
        if a[key][2] != b[key][2]:
            diffs.append(key)

    if not diffs:
        print("VERDICT: ZERO divergent buffers across the whole checksum stream.")
        return

    def phase_rank(k):
        try:
            return PHASES.index(k[2])
        except ValueError:
            return len(PHASES)

    diffs.sort(key=lambda k: (k[0], k[1], phase_rank(k), k[3]))
    first = diffs[0]
    print(
        f"\nFIRST DIVERGENT BUFFER: cap={first[0]} rep={first[1]} pt={first[2]} "
        f"nm={first[3]}{legend(first[3])}"
    )
    print(f"  clean : ptr={a[first][0]} n={a[first][1]} ck={a[first][2]}")
    print(f"  poison: ptr={b[first][0]} n={b[first][1]} ck={b[first][2]}")

    by_phase = defaultdict(list)
    for k in diffs:
        by_phase[(k[0], k[1], k[2])].append(k[3])
    print(f"\nDIVERGENT BUFFERS PER PHASE ({len(diffs)} total):")
    for key in sorted(
        by_phase,
        key=lambda k: (k[0], k[1], PHASES.index(k[2]) if k[2] in PHASES else 99),
    ):
        rep, pt = key[0], key[2]
        names = by_phase[key]
        take_names = [n for n in names if n.startswith("take:")]
        other = [n for n in names if not n.startswith("take:")]
        print(f"  cap={key[0]} rep={key[1]} pt={pt}: {len(names)} divergent")
        for n in other[:12]:
            print(f"    {n}")
        if len(other) > 12:
            print(f"    ... +{len(other)-12} more")
        for n in take_names[:12]:
            print(f"    {n}{legend(n)}")
        if len(take_names) > 12:
            print(f"    ... +{len(take_names)-12} more take sites")


if __name__ == "__main__":
    main()
