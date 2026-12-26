#!/usr/bin/env python3
"""ignition-loop #23 ign5: the intra-mixer stage-ladder bracket.

Parses the `[kv-cksum]` streams of an A/B pair (the ign5 intra-mixer
`<site>:mx:<stage>` checkpoints riding the same line format as the
SUB/KV walkers), aligns them by (pre, nm) -- FAILING CLOSED on any
alignment mismatch -- and, for every divergent prefill, walks the
stage ladder in LOGICAL pipeline order:

    L<l>:res_hc -> hc_a mx:{norm,down,lo,inj,up,mix} -> hc_a[:inj]
    -> blk_a -> hc_f mx:{...} -> hc_f[:inj] -> blk_f -> L<l>:res_hc:x

NOTE the mx lines are EMITTED at prefill exit (the device-slot flush)
while the SUB lines are emitted during the layer loop -- emission
order is NOT pipeline order, so the walk reorders by construction.
The FIRST divergent rung names the entry stage; the classification:

    res_hc            -> UPSTREAM (entering the layer)
    mx:norm           -> the H2D upload or the hc_norm kernel
    mx:down           -> THE DOWN GEMM (q4_gemm_dev_d2d down_inject)
    mx:lo / mx:inj    -> the split_silu kernel
    mx:up             -> THE UP GEMM
    mx:mix            -> the hc_mix kernel
    hc_a / hc_f       -> the D2H crossing (mx:mix clean + post-
                          download divergent)
    blk_* / res_hc:x  -> the downstream sublayers

Also reports the lo/inj column-locality profile of a down-GEMM entry
(lo divergent + inj clean = the corruption is confined to the lo
column range [0, lr) of the [m, lr+hc] output).
"""
import re
import sys

LINE = re.compile(
    r"\[kv-cksum\] pre=(\d+) m=(\d+) nm=(\S+) n=(\d+) ck=([0-9a-f]+)"
)

STAGES = ["norm", "down", "lo", "inj", "up", "mix"]


def parse(path):
    out = {}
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
        out[key] = ck
        ms[int(pre)] = int(mm)
    return out, ms


def ladder(n_layers=41):
    """(name, entry-class, clean-context name) in pipeline order."""
    seq = []
    for l in range(n_layers):
        L = f"L{l}"
        seq.append((f"{L}:res_hc", "UPSTREAM (res_hc entering)", None))
        for side, sub in (("hc_a", "ATTN"), ("hc_f", "FFN")):
            site = f"{L}:{side}"
            prev = f"{L}:res_hc" if side == "hc_a" else f"{L}:blk_a"
            seq.append((f"{site}:mx:norm", "H2D-upload-or-HC_NORM", prev))
            seq.append((f"{site}:mx:down", "DOWN-GEMM", f"{site}:mx:norm"))
            seq.append((f"{site}:mx:lo", "SPLIT_SILU", f"{site}:mx:down"))
            seq.append((f"{site}:mx:inj", "SPLIT_SILU", f"{site}:mx:down"))
            seq.append((f"{site}:mx:up", "UP-GEMM", f"{site}:mx:lo"))
            seq.append((f"{site}:mx:mix", "HC_MIX kernel", f"{site}:mx:up"))
            seq.append((f"{site}", "D2H-CROSSING", f"{site}:mx:mix"))
            seq.append((f"{site}:inj", "D2H-CROSSING", None))
            seq.append((f"{L}:blk_{'a' if side == 'hc_a' else 'f'}",
                         f"{sub}-sublayer (downstream)", None))
        seq.append((f"{L}:res_hc:x", "HC-COMBINE", None))
    return seq


def main():
    if len(sys.argv) < 3:
        print("usage: ignloop-mix-bracket.py <a.log> <b.log>")
        sys.exit(2)
    A, mA = parse(sys.argv[1])
    B, mB = parse(sys.argv[2])
    if A.keys() != B.keys():
        only_a = sorted(A.keys() - B.keys())[:8]
        only_b = sorted(B.keys() - A.keys())[:8]
        print(f"  ALIGNMENT ERROR: key sets differ ({len(A)} vs {len(B)} lines)")
        if only_a:
            print(f"    only in A: {only_a}")
        if only_b:
            print(f"    only in B: {only_b}")
        sys.exit(2)

    divs = [k for k in A if A[k] != B[k]]
    if not divs:
        print("  MIX-BRACKET: 0 divergences (all checkpoints bit-identical)")
        return

    chunk_m = max(mA.values()) if mA else 0
    pres_sorted = sorted({p for p, _ in A.keys()})
    chunk_of = {}
    ci = 0
    for p in pres_sorted:
        if mA.get(p) == chunk_m and chunk_m > 1:
            ci += 1
            chunk_of[p] = ci

    lad = ladder()
    hist = {}
    for p in sorted({p for p, _ in divs}):
        loc = f"chunk {chunk_of.get(p, '?')}" if p in chunk_of else "warmup"
        entry_nm, entry_cls, ctx_clean = None, "beyond-layers", None
        for nm, cls, ctx in lad:
            if (p, nm) in A and A[(p, nm)] != B[(p, nm)]:
                entry_nm, entry_cls, ctx_clean = nm, cls, ctx
                break
        line = f"  pre={p} ({loc}, m={mA.get(p)}): entry={entry_nm} -> {entry_cls}"
        extra = []
        if ctx_clean and (p, ctx_clean) in A and A[(p, ctx_clean)] == B[(p, ctx_clean)]:
            extra.append(f"[{ctx_clean} CLEAN]")
        if entry_cls == "DOWN-GEMM":
            site = entry_nm.rsplit(":mx:", 1)[0]
            prof = []
            for st in ("lo", "inj", "up", "mix"):
                k = (p, f"{site}:mx:{st}")
                prof.append(
                    f"{st}={'DIV' if k in A and A[k] != B[k] else 'clean'}"
                )
            hk = (p, site)
            prof.append(f"post-d2h={'DIV' if hk in A and A[k] != B[k] else 'clean'}")
            extra.append("(" + " ".join(prof) + ")")
        print(line + (" " + " ".join(extra) if extra else ""))
        hist[entry_cls] = hist.get(entry_cls, 0) + 1

    print(f"  aggregate: {len(divs)} divergent checkpoints over "
          f"{len({p for p, _ in divs})} prefill(s)")
    for k, v in sorted(hist.items(), key=lambda x: -x[1]):
        print(f"    {v}x {k}")


if __name__ == "__main__":
    main()
