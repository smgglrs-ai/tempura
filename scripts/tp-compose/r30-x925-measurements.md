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

ep_gate TOK=16 + 8 decodes, seg 256K slots 16, 3 runs per arm. The
9b99<->d33b pair rides 9b99 mlx5_1 <-> d33b mlx5_0 (the 10.13.0.0/31
cable). fp = e21633c7d65602f0 argmax=220 in ALL twelve rank-runs —
BIT-EXACT vs mono, which makes this the first WORLD-2 real-model
composed gate (the phase-1 fabric gate was world-3): the composition
holds at world 2 (16/2 heads split 8/8+1/1, vocab 248,320 divides
exactly, PLE 160,003,584 rows divide by 2). Per-rank shard 18.5 GB vs
mono 32.75 GiB.

| arm | prefill med | decode med |
|-----|-------------|------------|
| unpinned | 3.26 s (3.17/3.26/3.55) | 0.1762 s/step (min 0.1563, max 0.2906 — the A725 bimodality) |
| `taskset -c 5-9,15-19` | 2.20 s (2.16/2.20/2.66) | 0.1499 s/step (0.1485-0.1510 — tight) |
| **pinned delta** | **1.48x** | **1.18x** |

## THE TRANSFER ARGUMENT

The core-pinning effect is per-node CPU scheduling: mono (pure
per-node, no fabric, no collectives) lifts 1.22x prefill / 1.07x
decode; the world-2 composed pair (the parallel shape, one rank per
node) lifts 1.48x prefill / 1.18x decode — the parallel shape gains
MORE (both nodes' rank halves default-affinity land half their threads
on the A725 efficiency cores; the unpinned decode spread 0.156-0.291
is the visible A725 class). The effect transfers across world sizes on
this evidence; the world-3 confirmation is available post-battery if
the two shapes had disagreed (they did not).

