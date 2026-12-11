# ROUND 30 — the X925 big.LITTLE pinned-vs-unpinned measurements

The verified core map (all three GB10s, 2026-12-11): X925 perf = CPUs
5-9,15-19 (3.9 GHz); A725 = 0-4,10-14 (2.808 GHz). Every round-30-prior
GB10 CPU number was DEFAULT-AFFINITY (the O/S splits threads freely over
both clusters). These are the honest before/after pairs, measured
2026-12-11 at the round-30 phase-2 tip (d7ce048), warm cache, medians of
3, Qwen4-35B-A3B UD-Q4_K_M, ep_gate TOK=16 prefill + 8 decode steps.
The fingerprints are constant across affinity (scheduling, not
arithmetic — the standing proof for every number below).

## MONO (9b99, no fabric, per-node CPU scheduling — the cleanest signal)

| arm | prefill med | decode med |
|-----|-------------|------------|
| unpinned | 3.49 s (3.40/3.49/3.80) | 0.1850 s/step (0.183-0.217) |
| `taskset -c 5-9,15-19` | 2.87 s (2.66/2.87/2.96) | 0.1722 s/step (0.1714-0.1746) |
| **pinned delta** | **1.22x** | **1.07x** |

fp = e21633c7d65602f0 argmax=220 in ALL six runs.

## COMPOSED WORLD 2 (9b99 rank0 + d33b rank1, the parallel shape)

(filled below)
