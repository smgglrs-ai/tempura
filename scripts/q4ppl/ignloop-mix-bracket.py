#!/usr/bin/env python3
"""ignition-loop #23 ign5: the intra-mixer stage-ladder bracket.

Parses the `[kv-cksum]` streams of an A/B pair (the ign5 intra-mixer
`<site>:mx:<stage>` checkpoints riding the same line format as the
SUB/KV walkers), aligns them by (pre, nm) -- FAILING CLOSED on any
alignment mismatch -- and, for every divergent prefill, walks the
stage ladder of the entry mixer:

    res_hc -> mx:norm -> mx:down -> mx:lo -> mx:inj -> mx:up -> mx:mix
              -> [D2H] hc_a/hc_f[:inj] -> blk_a/blk_f -> res_hc:x

The FIRST divergent stage names the GEMM (or elementwise kernel, or
the D2H crossing where mx:mix is clean but the post-download hc_a
checkpoint diverges). Emits the per-chunk entry table + the aggregate
stage histogram across the pair set.
"""
import re
import sys

LINE = re.compile(
    r"\[kv-cksum\] pre=(\d+) m=(\d+) nm=(\S+) n=(\d+) ck=([0-9a-f]+)"
)

STAGE_ORDER = ["norm", "down", "lo", "inj", "up", "mix"]


def parse(path):
    out = {}
    order = []
    ms = {}
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if not m:
            continue
        pre, mm, nm, n, ck = m.groups()
        key = (int(pre), nm)
        if key in out and out[key] != ck:
            print(f"  ALIGNMENT ERROR: {path}: duplicate {key} with different ck")
            sys.exit(2)
        if key not in out:
            order.append(key)
        out[key] = ck
        ms[int(pre)] = int(mm)
    return out, order, ms


def site_of(nm):
    """'L12:hc_a:mx:down' -> ('L12:hc_a', 'down'); non-mx -> (site, None)."""
    if ":mx:" in nm:
        site, stage = nm.split(":mx:", 1)
        return site, stage
    base = nm.rsplit(":", 1)[0] if nm.endswith(":inj") else nm
    for suffix in (":hc_a", ":hc_f", ":blk_a", ":blk_f"):
        if base.endswith(suffix):
            return base, None
    return None, None


def main():
    if len(sys.argv) < 3:
        print("usage: ignloop-mix-bracket.py <a.log> <b.log> [<a.lp> <b.lp>]")
        sys.exit(2)
    A, orderA, mA = parse(sys.argv[1])
    B, orderB, mB = parse(sys.argv[2])
    if A.keys() != B.keys():
        only_a = sorted(A.keys() - B.keys())[:8]
        only_b = sorted(B.keys() - A.keys())[:8]
        print(f"  ALIGNMENT ERROR: key sets differ ({len(A)} vs {len(B)} lines)")
        if only_a:
            print(f"    only in A: {only_a}")
        if only_b:
            print(f"    only in B: {only_b}")
        sys.exit(2)

    divs = [k for k in orderA if A[k] != B[k]]
    if not divs:
        print("  MIX-BRACKET: 0 divergences (all checkpoints bit-identical)")
        return

    # chunk ordinals (max-m pres = chunk prefills)
    chunk_m = max(mA.values()) if mA else 0
    pres_sorted = sorted({p for p, _ in A.keys()})
    chunk_of = {}
    ci = 0
    for p in pres_sorted:
        if mA.get(p) == chunk_m and chunk_m > 1:
            ci += 1
            chunk_of[p] = ci

    hist = {}
    for p in sorted({p for p, _ in divs}):
        pre_divs = [nm for (pp, nm) in divs if pp == p]
        first = pre_divs[0]
        site, stage = site_of(first)
        # the ladder context: clean stages of the entry site before it
        ctx = ""
        if site and stage:
            ladder = []
            for st in STAGE_ORDER:
                k = (p, f"{site}:mx:{st}")
                if k in A:
                    ladder.append(("CLEAN" if A[k] == B[k] else "DIV") + f":{st}")
                if st == stage:
                    break
            ctx = " ".join(ladder)
            # D2H discriminator: mx:mix clean + post-download divergent
            k_mix = (p, f"{site}:mx:mix")
            k_host = (p, site)
            if k_mix in A and A[k_mix] == B[k_mix] and k_host in A and A[k_host] != B[k_host]:
                ctx += "  [D2H CROSSING: mx:mix CLEAN, post-download DIVERGENT]"
        loc = f"chunk {chunk_of.get(p, '?')}" if p in chunk_of else f"pre {p} (warmup)"
        print(f"  pre={p} ({loc}, m={mA.get(p)}): entry={first}")
        if ctx:
            print(f"    ladder: {ctx}")
        hist[first] = hist.get(first, 0) + 1

    print(f"  aggregate entries: {len(divs)} divergent checkpoints over "
          f"{len({p for p, _ in divs})} prefill(s)")
    for k, v in sorted(hist.items(), key=lambda x: -x[1]):
        print(f"    {v}x {k}")


if __name__ == "__main__":
    main()
