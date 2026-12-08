#!/usr/bin/env python3
"""Build GuideLLM jsonl datasets from fixed, hash-pinned sources.

Two datasets, both derived deterministically (seeded) so a rerun is
byte-identical:

  wikitext-single  -- single-turn completion-shaped prompts cut from the
                      eval corpus we already ship (wikitext-2-raw
                      wiki.test.raw). Prompt = a span of paragraphs, the
                      recorded continuation sets output_tokens_count.
  sharegpt-multi   -- multi-turn conversations from the ShareGPT
                      Vicuna-unfiltered snapshot. One jsonl row per
                      conversation, turn-suffixed columns (prompt_0..N,
                      output_tokens_count_0..N) which GuideLLM's column
                      mapper chains into one conversation DAG: turn N's
                      request prompt = all prior turns + the MODEL's own
                      generated replies (ignore_eos-fixed lengths), so
                      multi-turn prefix-cache reuse is exercised for real.

Token counts are computed with the EXACT serving tokenizer via the
target server's /tokenize endpoint (the server must be running) -- no
HF tokenizer download, no word-count approximation. Counts are exact
for the generated part by construction: GuideLLM asks for exactly
output_tokens_count tokens with ignore_eos. Prompt counts are raw-text
token counts; requests ride /v1/chat/completions (the production
path), so the served prompt adds the chat-template wrapper and the
server-reported usage is the authoritative input count.

Usage (inside the guidellm venv, server already up):
  guidellm-prep-datasets.py --server http://127.0.0.1:9840 \
      --out /data/guidellm-datasets/data/<tag> [--sharegpt-src FILE]

Output: <out>/wikitext-single.jsonl, <out>/sharegpt-multi.jsonl,
<out>/SOURCES.sha256 (source hashes, for the status record).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.request

WIKITEXT = "wiki.test.raw"
SHAREGPT_URL = (
    "https://huggingface.co/datasets/anon8231489123/"
    "ShareGPT_Vicuna_unfiltered/resolve/main/sharegpt.json"
)


def tokenize(server: str, text: str) -> list[int]:
    body = json.dumps({"content": text}).encode()
    req = urllib.request.Request(
        server.rstrip("/") + "/tokenize",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())["tokens"]
        except Exception as exc:  # noqa: BLE001
            if attempt == 4:
                raise
            print(f"  /tokenize retry ({exc})", file=sys.stderr)
            time.sleep(1.0)
    return []


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paragraphs(raw: str) -> list[str]:
    # wikitext-2-raw is LINE-based (one sentence/paragraph per line, no
    # blank-line separation); headings are " = = ... = =" lines and stay in
    # -- they are part of the real corpus distribution
    paras = []
    for block in raw.split("\n"):
        block = block.strip()
        if block and not block.startswith("<"):
            paras.append(block)
    return paras


def build_wikitext(out_dir: str, corpus: str, n_rows: int) -> str:
    raw = open(corpus, encoding="utf-8", errors="replace").read()
    paras = paragraphs(raw)
    rng = random.Random(20261208)
    rows = []
    i = 0
    while len(rows) < n_rows and i < len(paras) - 2:
        # prompt span: 1-12 lines (wikitext-2-raw lines are paragraph-sized,
        # ~65 tokens -- completion-request lengths of ~60-800 tokens); reply
        # span: the next 1-6 lines
        span = rng.randint(1, 12)
        reply_span = rng.randint(1, 6)
        prompt = "\n".join(paras[i : i + span])
        reply = "\n".join(paras[i + span : i + span + reply_span])
        i += span + reply_span
        if len(prompt) < 200:  # skip tiny heading-only spans
            continue
        p_tok = tokenize(SERVER, prompt)
        r_tok = tokenize(SERVER, reply)
        if not p_tok or not r_tok:
            continue
        out_n = min(len(r_tok), 512)
        rows.append(
            {
                "prompt": prompt,
                "prompt_tokens_count": len(p_tok),
                "output_tokens_count": out_n,
            }
        )
    path = f"{out_dir}/wikitext-single.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def build_sharegpt(out_dir: str, src: str, n_rows: int, total_budget: int) -> str:
    convs = json.load(open(src, encoding="utf-8", errors="replace"))
    rng = random.Random(20261208)
    rng.shuffle(convs)
    rows = []
    # cumulative prompt tokens at turn i = all user turns 0..i + all prior
    # model replies (each exactly output_tokens_count_j tokens: GuideLLM
    # requests fixed lengths with ignore_eos, so the generated part of the
    # history is token-exact by construction)
    total_budget = total_budget
    for conv in convs:
        if len(rows) >= n_rows:
            break
        turns = conv.get("conversations") or conv.get("turns") or []
        pairs = []
        expect_human = True
        for turn in turns:
            frm = turn.get("from", turn.get("role", ""))
            val = turn.get("value", turn.get("content", ""))
            if expect_human and frm in ("human", "user"):
                pairs.append([val, None])
                expect_human = False
            elif not expect_human and frm in ("gpt", "assistant", "chatgpt"):
                pairs[-1][1] = val
                expect_human = True
            else:
                pairs = []
                break  # non-alternating or system-leading: drop
        if len(pairs) < 2 or any(p[1] is None for p in pairs):
            continue
        pairs = pairs[:8]  # cap turns
        row = {}
        cum = 0
        for idx, (user, assistant) in enumerate(pairs):
            u_tok = tokenize(SERVER, user)
            a_tok = tokenize(SERVER, assistant)
            if not u_tok or not a_tok:
                cum = -1
                break
            out_n = min(len(a_tok), 512)
            cum = cum + out_n + len(u_tok) if idx else len(u_tok)
            if cum + out_n > total_budget and idx >= 1:
                break  # keep the turns accumulated so far
            row[f"prompt_{idx}"] = user
            row[f"output_tokens_count_{idx}"] = out_n
            row[f"prompt_tokens_count_{idx}"] = cum
        if not row:
            continue
        rows.append(row)
    path = f"{out_dir}/sharegpt-multi.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    global SERVER
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="tempura server base URL")
    ap.add_argument("--out", required=True, help="output dir for jsonl datasets")
    ap.add_argument(
        "--wikitext-corpus",
        default=None,
        help="path to wiki.test.raw (default: ~/.cache/tempura/eval/wikitext-2-raw)",
    )
    ap.add_argument("--sharegpt-src", default=None, help="path to sharegpt.json")
    ap.add_argument("--wikitext-rows", type=int, default=600)
    ap.add_argument("--sharegpt-rows", type=int, default=400)
    ap.add_argument(
        "--sharegpt-budget",
        type=int,
        default=6000,
        help="max total conversation tokens (prompt+outputs) per row",
    )
    args = ap.parse_args()
    SERVER = args.server

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    if not args.wikitext_corpus:
        base = os.path.expanduser("~/.cache/tempura/eval/wikitext-2-raw")
        # train split: ~8x the test split, enough unique rows that prompts
        # do not repeat inside one benchmark run (repeats would skew TTFT
        # via the prefix cache)
        args.wikitext_corpus = f"{base}/wiki.train.raw"
    if not os.path.exists(args.wikitext_corpus):
        for cand in (
            os.path.expanduser("~/.cache/tempura/eval/wikitext-2-raw/wiki.test.raw"),
            "/data/models/wiki.train.raw",
            "/data/models/wiki.test.raw",
        ):
            if os.path.exists(cand):
                args.wikitext_corpus = cand
                break
    if not os.path.exists(args.wikitext_corpus):
        sys.exit(f"FAIL: wikitext corpus not found at {args.wikitext_corpus}")

    hashes = [f"{sha256_file(args.wikitext_corpus)}  {args.wikitext_corpus}"]
    print(f"== wikitext-single -> {out_dir}")
    wt = build_wikitext(out_dir, args.wikitext_corpus, args.wikitext_rows)
    print(f"   wrote {wt}")

    if args.sharegpt_src:
        print(f"== sharegpt-multi -> {out_dir}")
        sg = build_sharegpt(out_dir, args.sharegpt_src, args.sharegpt_rows, args.sharegpt_budget)
        print(f"   wrote {sg}")
        hashes.append(f"{sha256_file(args.sharegpt_src)}  {args.sharegpt_src}")

    with open(f"{out_dir}/SOURCES.sha256", "w") as fh:
        fh.write("\n".join(hashes) + "\n")
    print(f"   source hashes -> {out_dir}/SOURCES.sha256")


SERVER = ""

if __name__ == "__main__":
    main()
