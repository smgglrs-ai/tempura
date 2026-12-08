#!/usr/bin/env python3
"""TTFT probe: streaming chat request; reports time-to-first-SSE-data-chunk
and total time. Usage: ttft_probe.py <port> [n_requests]"""
import json, sys, time, urllib.request

port = int(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
ntok = int(sys.argv[3]) if len(sys.argv) > 3 else 0
prompt = "The capital of France is"
if ntok > 0:
    prompt = ("The quick brown fox jumps over the lazy dog. " * (ntok // 10 + 1))[:ntok * 5]
body = json.dumps({
    "model": "m", "stream": True, "max_tokens": 8,
    "messages": [{"role": "user", "content": prompt}],
}).encode()
for r in range(n):
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            if line.startswith(b"data:") and b"delta" in line:
                ttft = time.perf_counter() - t0
                break
        resp.read()
    total = time.perf_counter() - t0
    print(f"req{r+1}: ttft={ttft:.3f}s total={total:.3f}s", flush=True)
