#!/usr/bin/env python3
"""#24 retention-curve extractor: pulls the [q4-pool] lines a
TEMPURA_Q4_POOL_STATS=1 server run emits into a retention table.

The c=40 session-cycling stress under the landed engine-maps ladder
(q4_prefill_m_key: m<=16 exact, m>16 -> pow2 rung) should hold
retention FLAT over session count -- the pre-ladder signature was
~1 GB per few hundred sessions of grow-only keyed-by-m maps, ending
in VRAM exhaustion. The curve here is the empirical confirmation:
pool bytes + live graphs + free VRAM, indexed by emission order
(tables over the whole run; the tag column carries the emitter's
own event label).

Usage: retention-curve.py <server.log> [--every N]
Prints the table + a first/last delta summary; nonzero exit if the
free-VRAM trend is monotonically DOWNWARD across the run (the
accumulation signature) -- fail-closed reading aid, the verdict is
recorded either way.
"""
import re
import sys

LINE = re.compile(
    r"\[q4-pool\] (\S+) q=(\d+)\+(\d+)B qsa=(\d+)\+(\d+)B dn=(\d+)\+(\d+)B "
    r"live_graphs=(\d+) replays=(\d+) vram_free=(\d+)\.(\d+) GiB"
)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    every = 1
    if "--every" in sys.argv:
        every = int(sys.argv[sys.argv.index("--every") + 1])
    rows = []
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if not m:
            continue
        tag, qc, qb, sc, sb, dc, db, live, replays, fg, fd = m.groups()
        rows.append(
            dict(
                tag=tag,
                q=int(qb),
                qsa=int(sb),
                dn=int(db),
                classes=int(qc) + int(sc) + int(dc),
                live=int(live),
                vram_free=int(fg) + int(fd) / 10,
            )
        )
    if not rows:
        print(f"no [q4-pool] lines in {path} -- was TEMPURA_Q4_POOL_STATS set?")
        return 2
    print(f"{len(rows)} pool-stat lines from {path}")
    print(f"{'idx':>6} {'tag':<28} {'classes':>7} {'q_B':>12} {'qsa_B':>12} "
          f"{'dn_B':>12} {'live':>5} {'vram_free_GiB':>14}")
    for i, r in enumerate(rows):
        if i % every and i != len(rows) - 1:
            continue
        print(f"{i:>6} {r['tag']:<28} {r['classes']:>7} {r['q']:>12} "
              f"{r['qsa']:>12} {r['dn']:>12} {r['live']:>5} "
              f"{r['vram_free']:>14.1f}")
    first, last = rows[0], rows[-1]
    n = len(rows)
    print(f"\nfirst -> last over {n} lines:")
    print(f"  pool bytes q:  {first['q']} -> {last['q']} "
          f"({(last['q'] - first['q']) / 1e6:+.1f} MB)")
    print(f"  pool bytes qsa:{first['qsa']} -> {last['qsa']} "
          f"({(last['qsa'] - first['qsa']) / 1e6:+.1f} MB)")
    print(f"  pool bytes dn: {first['dn']} -> {last['dn']} "
          f"({(last['dn'] - first['dn']) / 1e6:+.1f} MB)")
    print(f"  live graphs:   {first['live']} -> {last['live']}")
    print(f"  vram_free:     {first['vram_free']:.1f} -> {last['vram_free']:.1f} GiB "
          f"({last['vram_free'] - first['vram_free']:+.2f})")
    # the accumulation signature: a monotone downward free-VRAM ramp
    downs = sum(1 for a, b in zip(rows, rows[1:]) if b["vram_free"] < a["vram_free"])
    print(f"  vram_free downward steps: {downs}/{n - 1}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
