#!/usr/bin/env python3
"""vLLM perplexity arm -- the EXTERNAL ORACLE for the W4A16 family (tempura#57).

vLLM is the authority for GPTQ/AWQ checkpoints (llama.cpp has no AWQ path
and dequantizes GPTQ through a lossy GGUF detour), so the ppl gate for
W4A16-loaded models pairs tempura arms against vLLM's own execution on the
same checkpoint. This script replicates tempura's eval.rs semantics
EXACTLY (llama.cpp-compatible corpus perplexity):

  - tokens = tokenizer(corpus, add_special_tokens=False), BOS prepended
    when the model's tokenizer_config sets add_bos_token (the tempura dir
    arm does the same);
  - non-overlapping n_ctx chunks; chunk[0] replaced with BOS when set;
  - scored positions [n_ctx/2, n_ctx-2]: NLL of chunk[j+1] given
    chunk[0..=j]; count = n_ctx - 1 - n_ctx/2 per chunk;
  - ppl = exp(sum(nll) / count).

Output: a PplRecord JSON (tools/bench-gpu/src/ppl_record.rs schema) with
the same join key the tempura arms write -- model_sha256 is the
sha256_model_dir fingerprint (sorted (name, sha256(content)) over
config.json + *.safetensors), git_sha is the tempura tree under
comparison.

Run (fishtank, the venv at /data/w4a16/venv):
  /data/w4a16/venv/bin/python scripts/vllm-ppl.py \
      /data/models/gptq-census/Qwen2.5-0.5B-Instruct-GPTQ-Int4 \
      corpus.raw --out vllm-cuda.json --git-sha $(git rev-parse HEAD)
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_model_dir(d: str) -> str:
    """Mirror of sha256_model_dir in bench_perplexity.rs (the join key)."""
    names = []
    for entry in os.listdir(d):
        p = os.path.join(d, entry)
        if not os.path.isfile(p):
            continue
        if entry == "config.json" or entry.endswith(".safetensors"):
            names.append(entry)
    names.sort()
    h = hashlib.sha256()
    for n in names:
        h.update(n.encode())
        h.update(b"\0")
        h.update(sha256_file(os.path.join(d, n)).encode())
        h.update(b"\n")
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("corpus")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-ctx", type=int, default=512)
    ap.add_argument("--max-chunks", type=int, default=32)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--git-sha", default=os.environ.get("GIT_SHA", "unknown"))
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    add_bos = bool(getattr(tok, "add_bos_token", False))
    bos = None
    if add_bos:
        bos = tok.bos_token_id
        if bos is None:
            print("FAIL-CLOSED: add_bos_token set but no bos_token_id", file=sys.stderr)
            return 2

    with open(args.corpus, "r", encoding="utf-8") as f:
        text = f.read()
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if add_bos:
        ids = [bos] + ids
    print(f"corpus: {len(text)} chars -> {len(ids)} tokens (add_bos={add_bos})")

    n_ctx = args.n_ctx
    if len(ids) < n_ctx:
        print("corpus too short for one chunk", file=sys.stderr)
        return 2
    n_chunk_max = len(ids) // n_ctx
    n_chunk = min(args.max_chunks, n_chunk_max)
    first = n_ctx // 2
    chunks = []
    for i in range(args.offset, args.offset + n_chunk):
        c = list(ids[i * n_ctx : (i + 1) * n_ctx])
        if bos is not None:
            c[0] = bos
        chunks.append(c)

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model_dir,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=n_ctx + 16,
        disable_log_stats=True,
    )
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": c} for c in chunks], sp)

    nll = 0.0
    count = 0
    nan_steps = 0
    for ci, out in enumerate(outs):
        plps = out.prompt_logprobs
        if len(plps) != n_ctx:
            print(f"chunk {ci}: vLLM returned {len(plps)} logprob slots", file=sys.stderr)
            return 2
        # scored positions: j in [first, n_ctx-2] -> logprob at index j+1
        for j in range(first, n_ctx - 1):
            d = plps[j + 1]
            tok_id = chunks[ci][j + 1]
            lp = None if d is None else d.get(tok_id)
            if lp is None:
                nan_steps += 1
                continue
            nll += -lp.logprob
            count += 1
        if (ci + 1) % 8 == 0:
            print(f"  chunk {ci+1}/{n_chunk}: nll={nll:.4f} count={count}")

    elapsed = time.time() - t0
    ppl = math.exp(nll / count) if count else float("nan")

    import vllm

    record = {
        "schema": 1,
        "git_sha": args.git_sha,
        "model_path": os.path.abspath(args.model_dir),
        "model_sha256": sha256_model_dir(args.model_dir),
        "engine": "vllm",
        "device": "cuda",
        "corpus_path": os.path.abspath(args.corpus),
        "corpus_sha256": sha256_file(args.corpus),
        "n_ctx": n_ctx,
        "max_chunks": args.max_chunks,
        "chunk_offset": args.offset,
        "nll": nll,
        "ppl": ppl,
        "count": count,
        "chunks": n_chunk,
        "nan_steps": nan_steps,
        "elapsed_s": elapsed,
        "bisect_env": {
            k: v for k, v in os.environ.items() if k.startswith("TEMPURA_")
        },
        "engine_version": f"vllm {vllm.__version__}",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "artifact_path": None,
        "artifact_sha256": None,
    }
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1)
    print(f"vLLM arm: ppl={ppl:.4f} nll={nll:.4f} count={count} nan={nan_steps} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
