#!/usr/bin/env python3
"""ignloop #23: aggregate the arm-kv pairs against the canonical quiet
reference -- per side, the first divergent (pre, buffer) in model-layer
order; 'logits-only' = clean writes with a divergent head output."""
import re
import subprocess
import sys

LINE = re.compile(
    r"\[kv-cksum\] pre=(\d+) m=(\d+) nm=(\S+) n=(\d+) ck=([0-9a-f]+)"
)


def parse(p):
    out = {}
    for line in open(p, errors="replace"):
        m = LINE.search(line)
        if m:
            out[(int(m.group(1)), m.group(3))] = m.group(5)
    return out


def first_div(X, REF):
    divs = [k for k in X if k in REF and X[k] != REF[k]]
    lay = [k for k in divs if k[1].startswith("L")]
    if lay:
        return f"{lay[0][0]}:{lay[0][1]}"
    if divs:
        return "logits-only"
    return "clean"


def main():
    ref = sys.argv[1]
    pfx = sys.argv[2]
    n = int(sys.argv[3])
    REF = parse(ref)
    for p in range(1, n + 1):
        try:
            A = parse(f"ppl-gate-runs/q4ppl/ignloop/{pfx}{p}a.log")
            B = parse(f"ppl-gate-runs/q4ppl/ignloop/{pfx}{p}b.log")
        except FileNotFoundError:
            continue
        lp = subprocess.run(
            [
                "diff",
                "-q",
                f"ppl-gate-runs/q4ppl/ignloop/{pfx}{p}a.lp.txt",
                f"ppl-gate-runs/q4ppl/ignloop/{pfx}{p}b.lp.txt",
            ],
            capture_output=True,
        )
        lpstate = "DIFF" if lp.returncode else "clean"
        print(
            f"pair {p:>2} | lp {lpstate:>5} | a: {first_div(A, REF):>22} | b: {first_div(B, REF):>22}"
        )


if __name__ == "__main__":
    main()
