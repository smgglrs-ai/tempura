#!/usr/bin/env python3
"""ignloop #23 discriminator (c): the 32-chunk session-grain rate table.

Splits the lp dumps of an s32 pair into 255-position chunks and reports,
per chunk: divergent or not, the first divergent position, the first
Δlp, and the divergent-position count. Aggregate: the per-chunk
divergence rate, the per-RUN divergent-chunk counts, and the Δlp class
distribution (the recorded small ±0.0005 vs large ±0.2-0.46 classes)."""
import sys


def load(p):
    return [float(x) for x in open(p).read().split()]


def main():
    if len(sys.argv) < 3:
        print("usage: ignloop-s32-chunks.py <a.lp> <b.lp> [per_chunk=255]")
        sys.exit(2)
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 255
    assert len(a) == len(b), f"length mismatch {len(a)} vs {len(b)}"
    n_chunks = len(a) // per
    div_chunks = 0
    classes = {"small": 0, "mid": 0, "large": 0}
    print("chunk | state  | firstpos | dlp(first)      | ndiff")
    for c in range(n_chunks):
        sa = a[c * per : (c + 1) * per]
        sb = b[c * per : (c + 1) * per]
        d = [(i, x, y) for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
        if not d:
            print(f"{c + 1:>5} | clean  | -        | -               | 0")
            continue
        div_chunks += 1
        i, x, y = d[0]
        dlp = y - x
        ad = abs(dlp)
        cls = "small" if ad < 0.005 else ("large" if ad > 0.05 else "mid")
        classes[cls] += 1
        print(f"{c + 1:>5} | DIVERG | {i:>8} | {dlp:+.6f}       | {len(d)}")
    print(
        f"=== {div_chunks}/{n_chunks} chunks diverged; classes: {classes}"
    )


if __name__ == "__main__":
    main()
