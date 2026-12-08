#!/usr/bin/env python3
"""4-concurrent-sessions smoke: distinct streaming chat requests in
parallel against a running tempura server; prints per-request status."""
import json, sys, threading, time, urllib.request

port = int(sys.argv[1])
prompts = [
    "The capital of France is",
    "Write two sentences about the ocean.",
    "List three primary colors.",
    "Explain briefly why the sky is blue.",
]
results = [None] * 4

def run(i, prompt):
    body = json.dumps({"model": "m", "stream": True, "max_tokens": 24,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        text, ntok = "", 0
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                if line.startswith(b"data:") and b"delta" in line:
                    try:
                        d = json.loads(line[5:])
                        c = d["choices"][0]["delta"]
                        text += c.get("content", "") + c.get("reasoning_content", "")
                        ntok += 1
                    except Exception:
                        pass
        results[i] = f"req{i+1}: OK tokens={ntok} wall={time.perf_counter()-t0:.1f}s text={text[:80]!r}"
    except Exception as e:
        results[i] = f"req{i+1}: FAILED {e}"

threads = [threading.Thread(target=run, args=(i, p)) for i, p in enumerate(prompts)]
t0 = time.perf_counter()
for t in threads: t.start()
for t in threads: t.join()
print(f"4-concurrent smoke: wall={time.perf_counter()-t0:.1f}s")
for r in results: print(r)
