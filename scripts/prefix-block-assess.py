#!/usr/bin/env python3
"""Block-granular prefix-entry assessment (the 2026-12-08e recorded
follow-up, assessed honestly BEFORE building).

Inputs: a derived sharegpt-multi jsonl (scripts/guidellm-prep-
datasets.py output; per-model, token counts computed with the serving
tokenizer) + optionally the engine hit log of a GuideLLM run
("prefix cache hit for X: M/N prompt tokens reused" lines).

What it quantifies, per turn-N request (N >= 1):

  TODAY (full-prompt entries, prompt-span KV stored at prefill
  completion): the reusable span is turn N-1's PROMPT -- the new
  turn's prompt adds the model's GENERATED reply (exactly
  output_tokens_count_{N-1} tokens, ignore_eos) before the new user
  message, and that reply's KV was never stored.  Ideal coverage
  ~= prompt_tokens_count_{N-1}; storage across the chain is O(N^2)
  (every entry re-stores the whole shared prefix).

  BLOCK-GRANULAR (16-token blocks, reply KV appended as decode
  produces it): coverage ~= prompt_tokens_count_{N-1} +
  output_tokens_count_{N-1} (everything but the new user message);
  the shared prefix is stored ONCE (O(final) storage, radix-shared).

The reply is the DOMINANT reusable span on this workload exactly
because GuideLLM fixes reply lengths -- the marginal win is therefore
an upper bound for real multi-turn traffic too (any workload whose
context is mostly prior model output).

Usage:
  prefix-block-assess.py <sharegpt-multi.jsonl> [--hits-log LOG]
Prints the per-request coverage table + aggregates to stdout.
"""

from __future__ import annotations

import argparse
import json
import re
import sys


def load_rows(path: str):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def turns_of(row: dict):
    i, turns = 0, []
    while f"prompt_{i}" in row:
        turns.append(
            (
                row[f"prompt_tokens_count_{i}"],
                int(row[f"output_tokens_count_{i}"]),
            )
        )
        i += 1
    return turns


HIT_RE = re.compile(r"prefix cache hit for ([^:]+): (\d+)/(\d+) prompt tokens reused")


def load_hits(path: str):
    """matched/N per hit, ordered by arrival (lampshade: request ids are
    unique per request, so ordering is the log's)."""
    hits = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = HIT_RE.search(line)
            if m:
                hits.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--hits-log", default=None)
    args = ap.parse_args()

    rows = load_rows(args.jsonl)

    n_req = 0  # all turn-0..K requests
    n_turn_gt0 = 0
    today_match = 0
    block_match = 0
    full_prompt = 0
    miss_today = 0  # turn>=1 requests whose prior turn is not a stored entry
    o_n_storage = 0  # today's O(N^2) storage: sum of every entry's prompt span
    o_final_storage = 0  # block storage: final-turn token count per conv
    per_req = []

    for row in rows:
        turns = turns_of(row)
        if not turns:
            continue
        o_final_storage += turns[-1][0]
        for n, (pc, out) in enumerate(turns):
            n_req += 1
            if n == 0:
                continue
            n_turn_gt0 += 1
            prev_pc, prev_out = turns[n - 1]
            o_n_storage += prev_pc
            # today: prior turn's prompt span (capped at this prompt)
            t = min(prev_pc, max(pc - 1, 0))
            # block: prior prompt + generated reply (capped likewise)
            b = min(prev_pc + prev_out, max(pc - 1, 0))
            today_match += t
            block_match += b
            full_prompt += pc
            if t < 16:
                miss_today += 1
            per_req.append((pc, t, b))

    hits = load_hits(args.hits_log) if args.hits_log else []
    print(f"requests total: {n_req} (turn>=1: {n_turn_gt0})")
    print(f"hits observed in log: {len(hits)}")
    if hits:
        m_sum = sum(h[1] for h in hits)
        n_sum = sum(h[2] for h in hits)
        print(
            f"measured TODAY match: {m_sum}/{n_sum} = "
            f"{100.0 * m_sum / max(n_sum, 1):.1f}% of prompt tokens"
        )
        depth = sorted(h[1] for h in hits)
        med = depth[len(depth) // 2] if depth else 0
        print(f"measured matched-depth: min {depth[0] if depth else 0} / p50 {med} / max {depth[-1] if depth else 0}")
    if full_prompt:
        print(
            f"static ceiling  TODAY : {today_match}/{full_prompt} = "
            f"{100.0 * today_match / full_prompt:.1f}% of turn>=1 prompt tokens"
        )
        print(
            f"static ceiling  BLOCK : {block_match}/{full_prompt} = "
            f"{100.0 * block_match / full_prompt:.1f}% of turn>=1 prompt tokens"
        )
        print(
            f"marginal block win: +{block_match - today_match} tokens "
            f"(x{(block_match / max(today_match, 1)):.2f} deeper matches)"
        )
    print(
        f"storage: full-prompt entries {o_n_storage} tokens (O(N^2) re-storage) "
        f"vs block radix {o_final_storage} tokens"
    )
    print(f"turn>=1 requests a block scheme could NOT help (tiny prefix): {miss_today}")


if __name__ == "__main__":
    sys.exit(main())
