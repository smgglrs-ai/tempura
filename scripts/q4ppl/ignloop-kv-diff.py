#!/usr/bin/env python3
"""ignition-loop #23 discriminator (a): the prefill-exit KV-checksum
differ.

Parses the `[kv-cksum] pre=<r> m=<m> nm=<name> n=<elems> ck=<hash>`
streams emitted by TEMPURA_Q4_KV_CKSUM=1 from the two sides of a churn
pair, aligns them by (pre, nm), and reports:
  - the FIRST divergent buffer in (pre, emission) order -- the entry
    stage: pre names WHICH prefill (chunk), nm names WHICH layer
    (L<layer>:k/v/gdn/...) or the logits,
  - the full divergence table per prefill,
  - the cross-check against the lp dumps (which chunk/position the
    scored output diverged at) -- a clean prefill-exit snapshot under
    a divergent scored output indicts the bridge/decode instead.
FAILS CLOSED: alignment mismatches (a name present on one side only,
different m, different n) are reported as such, never smoothed over.
"""
import re
import sys

LINE = re.compile(
    r"\[kv-cksum\] pre=(\d+) m=(\d+) nm=(\S+) n=(\d+) ck=([0-9a-f]+)"
)


def parse(path):
    out = {}
    ms = {}
    ns = {}
    order = []
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if not m:
            continue
        pre, mm, nm, n, ck = m.groups()
        key = (int(pre), nm)
        if key in out and out[key] != ck:
            print(f"  ALIGNMENT ERROR: {path}: duplicate {key} with different ck")
            sys.exit(2)
        if key in out and ns[key] != int(n):
            print(f"  ALIGNMENT ERROR: {path}: duplicate {key} with different n")
            sys.exit(2)
        if key not in out:
            order.append(key)
            ns[key] = int(n)
        out[key] = ck
        ms[int(pre)] = int(mm)
    return out, ms, ns, order


def lp_chunk_map(path_a, path_b, per_chunk=255):
    """(first_divergent_index, chunk, pos, n_diffs) or None."""
    try:
        a = [float(x) for x in open(path_a).read().split()]
        b = [float(x) for x in open(path_b).read().split()]
    except (OSError, ValueError):
        return None
    if len(a) != len(b):
        print(f"  lp dump length mismatch: {len(a)} vs {len(b)}")
        return None
    d = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if not d:
        return (None, 0, 0, 0)
    i = d[0]
    return (i, i // per_chunk + 1, i % per_chunk, len(d))


def main():
    if len(sys.argv) < 3:
        print("usage: ignloop-kv-diff.py <a.log> <b.log> [<a.lp> <b.lp>]")
        sys.exit(2)
    A, mA, nA, orderA = parse(sys.argv[1])
    B, mB, nB, orderB = parse(sys.argv[2])
    if A.keys() != B.keys():
        only_a = sorted(A.keys() - B.keys())[:8]
        only_b = sorted(B.keys() - A.keys())[:8]
        print(f"  ALIGNMENT ERROR: key sets differ ({len(A)} vs {len(B)} lines)")
        if only_a:
            print(f"    only in A: {only_a}")
        if only_b:
            print(f"    only in B: {only_b}")
        sys.exit(2)
    bad_n = [k for k in A if nA[k] != nB[k]]
    if bad_n:
        print(f"  ALIGNMENT ERROR: {len(bad_n)} buffers with DIFFERENT n (length artifact, not content):")
        for k in bad_n[:8]:
            print(f"    {k}: nA={nA[k]} nB={nB[k]}")
        sys.exit(2)

    # chunk ordinals: pres whose m equals the chunk-prefill m (max m
    # among pres), in order -> chunk 1, 2, ...
    chunk_m = max(mA.values()) if mA else 0
    pres_sorted = sorted({p for p, _ in A.keys()})
    chunk_of = {}
    ci = 0
    for p in pres_sorted:
        if mA.get(p) == chunk_m and chunk_m > 1:
            ci += 1
            chunk_of[p] = ci

    divs = []
    for key in orderA:  # emission order = (pre, model-layer) order
        if A[key] != B[key]:
            divs.append(key)
    if not divs:
        print("  KV-CKSUM: 0 divergences (all prefills bit-identical)")
    else:
        first = divs[0]
        p0, nm0 = first
        loc = f"chunk {chunk_of.get(p0, '?')}" if p0 in chunk_of else f"pre {p0} (warmup)"
        print(f"  KV-CKSUM FIRST DIVERGENCE (emission order): pre={p0} ({loc}) nm={nm0}")
        # first divergence in MODEL-LAYER order (skips logits/ple -- the
        # layer granularity names the entry stage)
        layer_divs = [k for k in divs if k[1].startswith("L")]
        if layer_divs:
            pl, nml = layer_divs[0]
            loc = f"chunk {chunk_of.get(pl, '?')}" if pl in chunk_of else f"pre {pl} (warmup)"
            print(f"  KV-CKSUM FIRST DIVERGENT LAYER: pre={pl} ({loc}) nm={nml}")
        # the res_hc boundary: the hidden stream entering each layer. The
        # highest CLEAN res_hc layer + first DIVERGENT res_hc layer bracket
        # the entry: entry is inside the layer AFTER the last clean entry.
        resh = [(p, n) for (p, n) in divs if n.endswith(":res_hc")]
        if resh:
            p0r, nm0r = resh[0]
            loc = f"chunk {chunk_of.get(p0r, '?')}" if p0r in chunk_of else f"pre {p0r} (warmup)"
            entry_layer = nm0r.split(":")[0][1:]
            clean_below = ""
            prev = f"L{int(entry_layer) - 1}"
            if (p0r, f"{prev}:res_hc") in A and A[(p0r, f"{prev}:res_hc")] == B[(p0r, f"{prev}:res_hc")]:
                clean_below = f" (res_hc CLEAN entering {prev} -- the entry is INSIDE layer {entry_layer})"
            print(f"  RES_HC FIRST DIVERGENCE: pre={p0r} ({loc}) nm={nm0r}{clean_below}")
        else:
            print("  RES_HC: no hidden-stream divergence (all res_hc bit-identical)")
        print(f"  total divergent buffers: {len(divs)}")
        by_pre = {}
        for p, nm in divs:
            by_pre.setdefault(p, []).append(nm)
        for p in sorted(by_pre):
            loc = f"chunk {chunk_of.get(p, '?')}" if p in chunk_of else "warmup"
            nms = by_pre[p]
            print(f"    pre={p} ({loc}, m={mA.get(p)}): {len(nms)} divergent:")
            for nm in nms[:14]:
                print(f"      {nm}")
            if len(nms) > 14:
                print(f"      ... +{len(nms) - 14} more")

    if len(sys.argv) >= 5:
        r = lp_chunk_map(sys.argv[3], sys.argv[4])
        if r is None:
            print("  lp cross-check: unavailable")
        else:
            i, ch, pos, n = r
            if i is None:
                print("  lp cross-check: 0 divergences (pair clean)")
            else:
                print(
                    f"  lp cross-check: first diff at index {i} = chunk {ch} pos {pos} ({n} total)"
                )


if __name__ == "__main__":
    main()
