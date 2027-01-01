#!/usr/bin/env python3
"""#51 the teacher-forced anchor comparison — the cross-engine bar for
tp-server-equivalence (the "edge of chaos" treatment, org AGENTS
practice 4: free-running greedy text identity is NOT comparable across
f32 association classes; teacher-forced nll + per-position argmax
agreement are).

Inputs: the tp_gate `mono --tf` log and the two `rank --tf` logs, all
over the SAME deterministic pseudo-token sequence. Verdicts:

  1. rank-vs-rank bit-identity (the like-for-like contract: the two
     sharded ranks run identical collectives and must produce
     bit-identical TFSTEP lines);
  2. nll band: |log(nll_tp / nll_mono)| <= log(NLL_BAND);
  3. argmax agreement >= AGREEMENT_FLOOR, and EVERY divergence must be
     a NEAR-TIE (the smaller of the two arms' top-2 gaps below
     NEAR_TIE_GAP) — a wide-gap flip is a REAL divergence and FAILS;
  4. per-step |delta nll| <= MAX_STEP_DELTA (a real break is O(1);
     the association class is ~1e-3).

The bands are RELATIVE (TP vs mono on the SAME tree): absolute ppl
quality is owned by scripts/ppl-gate.sh (external llama.cpp ground
truth) and the tp-gen fingerprint gates (bit-exact vs the
order-faithful reference) — this anchor owns the CROSS-ENGINE claim.
Fail-closed: non-finite values fail, a missing step fails, a sequence
mismatch fails (the arms are not comparable).
"""

import math
import struct
import sys

# Calibrated on fishtank, Qwen3-0.6B-Q8_0, 2027-01-01 (the #51 round,
# 128-token prefill + 160 teacher-forced steps): the association class
# measured nll-ratio 0.9989, argmax agreement 0.975 (4/160 flips, all
# near-ties, min top-2 gap <= 0.075), per-step |delta nll| mean 0.034 /
# p99 0.22 / max 0.60 (the tail: low-probability teacher tokens amplify
# small logit shifts, and each arm's own KV history compounds the
# association divergence). Bands pinned with >=3x headroom over the
# measured class; a REAL break (wrong shard, bad gather) moves the
# nll ratio by 5-50%, collapses agreement, flips wide-gap positions,
# and shifts the per-step MEAN by orders of magnitude — it fails every
# band, not just one.
NLL_BAND = 1.01
AGREEMENT_FLOOR = 0.90
NEAR_TIE_GAP = 0.25
MEAN_STEP_DELTA = 0.25
MAX_STEP_DELTA = 2.0


def f32_from_hex(h: str) -> float:
    return struct.unpack(">f", bytes.fromhex(h))[0]


def parse(path: str):
    steps = {}
    nll = None
    for line in open(path):
        f = line.split()
        if len(f) == 9 and f[0] == "TP-GATE" and f[1] == "TFSTEP":
            steps[int(f[3])] = {
                "next": int(f[4]),
                "argmax": int(f[5]),
                "l0": f32_from_hex(f[6]),
                "l1": f32_from_hex(f[7]),
                "nll": float(f[8]),
            }
        elif len(f) >= 5 and f[0] == "TP-GATE" and f[1] == "TF":
            for kv in f[3:]:
                k, _, v = kv.partition("=")
                if k == "nll":
                    nll = float(v)
    return steps, nll


def die(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def main() -> None:
    if len(sys.argv) != 4:
        die(f"usage: {sys.argv[0]} <tf_mono.log> <tf_rank0.log> <tf_rank1.log>")
    mono, mono_nll = parse(sys.argv[1])
    r0, r0_nll = parse(sys.argv[2])
    r1, r1_nll = parse(sys.argv[3])

    if not mono:
        die("the mono arm produced no TFSTEP lines")
    for name, n in (("mono", mono_nll), ("rank0", r0_nll), ("rank1", r1_nll)):
        if n is None or not math.isfinite(n):
            die(f"the {name} arm has no finite nll")

    # 1. rank-vs-rank bit-identity.
    if r0 != r1 or r0_nll != r1_nll:
        for i in sorted(set(r0) | set(r1)):
            if r0.get(i) != r1.get(i):
                die(f"rank0/rank1 TFSTEP {i} diverges: {r0.get(i)} vs {r1.get(i)}")
        die(f"rank nll divergence {r0_nll!r} vs {r1_nll!r}")
    print(f"rank agreement: PASS (bit-identical TFSTEP lines, nll {r0_nll:.9f})")

    # The arms must score the SAME teacher sequence to be comparable.
    if set(mono) != set(r0):
        die(f"step sets differ (mono {len(mono)} vs tp {len(r0)})")
    for i in sorted(mono):
        if mono[i]["next"] != r0[i]["next"]:
            die(f"teacher sequence diverges at step {i}")
        if not (math.isfinite(mono[i]["nll"]) and math.isfinite(r0[i]["nll"])):
            die(f"non-finite per-step nll at step {i}")

    # 2. nll band.
    ratio = r0_nll / mono_nll
    if abs(math.log(ratio)) > math.log(NLL_BAND):
        die(f"nll ratio {ratio:.6f} outside the band [1/{NLL_BAND}, {NLL_BAND}] "
            f"(mono {mono_nll:.6f} vs tp {r0_nll:.6f})")
    print(f"nll band: PASS (ratio {ratio:.6f} within {NLL_BAND}; "
          f"mono {mono_nll:.6f} vs tp {r0_nll:.6f})")

    # 3. argmax agreement + the near-tie decomposition.
    flips = []
    for i in sorted(mono):
        if mono[i]["argmax"] != r0[i]["argmax"]:
            gap_m = mono[i]["l0"] - mono[i]["l1"]
            gap_t = r0[i]["l0"] - r0[i]["l1"]
            flips.append((i, mono[i]["argmax"], r0[i]["argmax"], gap_m, gap_t))
            if min(gap_m, gap_t) >= NEAR_TIE_GAP:
                die(f"step {i}: argmax flip with a WIDE gap (mono top-2 {gap_m:.4f}, "
                    f"tp top-2 {gap_t:.4f}) — REAL divergence, not the association class")
    agreement = 1.0 - len(flips) / len(mono)
    if agreement < AGREEMENT_FLOOR:
        die(f"argmax agreement {agreement:.3f} < floor {AGREEMENT_FLOOR} "
            f"({len(flips)}/{len(mono)} flips)")
    print(f"argmax agreement: PASS ({agreement:.3f}, {len(flips)}/{len(mono)} flips)")
    for i, am, at, gm, gt in flips:
        print(f"  flip at step {i}: mono argmax {am} (top-2 gap {gm:.6f}) vs "
              f"tp argmax {at} (top-2 gap {gt:.6f}) — near-tie, the association class")

    # 4. per-step delta bounds. The MEAN is the discriminator (stable,
    #    a real break shifts it by orders of magnitude); the MAX is a
    #    catastrophic guard over the association class's heavy tail
    #    (low-probability teacher tokens + compounding KV history).
    deltas = [abs(mono[i]["nll"] - r0[i]["nll"]) for i in mono]
    mean_delta = sum(deltas) / len(deltas)
    worst = max(deltas)
    if mean_delta > MEAN_STEP_DELTA:
        die(f"per-step mean |delta nll| {mean_delta:.6f} > {MEAN_STEP_DELTA}")
    if worst > MAX_STEP_DELTA:
        die(f"per-step max |delta nll| {worst:.6f} > {MAX_STEP_DELTA}")
    print(f"per-step delta: PASS (mean {mean_delta:.6f} <= {MEAN_STEP_DELTA}, "
          f"max {worst:.6f} <= {MAX_STEP_DELTA})")

    print("TF-ANCHOR PASS")


if __name__ == "__main__":
    main()
