#!/usr/bin/env bash
# npu-serve-smoke.sh — the #52 serving smoke (the live request->tokens
# gate for `tempura serve --device npu`). One NPU host, one server, the
# f16-ov (or int4-ov) blob via TEMPURA_NPU_BLOB, the GGUF as the
# tokenizer/config source.
#
# Arms (each records its transcript under $OUT):
#   1. chat non-stream greedy       — /v1/chat/completions, 24 tokens
#   2. completions greedy           — /v1/completions, 24 tokens
#   3. chat stream (SSE)            — the concatenated stream must equal
#                                      the non-stream text (the PD gate's
#                                      discipline)
#   4. concurrent sessions          — two chats in flight; the blob's
#                                      carried window parks/restores per
#                                      session switch (both must complete
#                                      with coherent text, not the other
#                                      session's)
#   5. context-limit rejection      — prompt+max_tokens beyond the blob's
#                                      static window -> clean 400
#
# usage: scripts/npu-serve-smoke.sh <model.gguf> <out-dir> [port]
set -euo pipefail

MODEL="${1:?usage: npu-serve-smoke.sh <model.gguf> <out-dir> [port]}"
OUT="${2:?}"
PORT="${3:-18085}"
: "${TEMPURA_NPU_BLOB:?TEMPURA_NPU_BLOB must name the compiled .blob}"
BIN="$(dirname "$0")/../target/release/tempura"
[ -x "$BIN" ] || { echo "build first: cargo build -p tempura --features npu-intel --release"; exit 1; }

mkdir -p "$OUT"
LOG="$OUT/server.log"

echo "=== starting npu server on :$PORT (blob $TEMPURA_NPU_BLOB) ==="
"$BIN" serve --model "$MODEL" --device npu --port "$PORT" >"$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
    sleep 1
done
curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null
grep -o "static window [0-9]*" "$LOG" | head -1 || true
grep -o "sha256 [0-9a-f]*" "$LOG" | head -1 || true

echo "=== arm 1: chat non-stream greedy ==="
curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen","messages":[{"role":"user","content":"Name three primary colors and stop."}],"max_tokens":24,"temperature":0}' \
    | tee "$OUT/chat.json"
echo

echo "=== arm 2: completions greedy ==="
curl -fsS "http://127.0.0.1:$PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen","prompt":"The capital of France is","max_tokens":24,"temperature":0}' \
    | tee "$OUT/completions.json"
echo

echo "=== arm 3: chat stream vs non-stream parity ==="
curl -fsS -N "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen","messages":[{"role":"user","content":"Name three primary colors and stop."}],"max_tokens":24,"temperature":0,"stream":true}' \
    > "$OUT/chat-stream.sse"
python3 - "$OUT" <<'PYEOF'
import json, sys
out = sys.argv[1]
nonstream = json.load(open(f"{out}/chat.json"))["choices"][0]["message"]["content"]
streamed = ""
for line in open(f"{out}/chat-stream.sse"):
    line = line.strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
        continue
    chunk = json.loads(line[len("data: "):])
    delta = chunk["choices"][0].get("delta", {}).get("content")
    if delta:
        streamed += delta
print(f"  non-stream: {nonstream!r}")
print(f"  streamed  : {streamed!r}")
assert nonstream == streamed, "stream/non-stream text mismatch"
print("  PARITY OK")
PYEOF

echo "=== arm 4: two concurrent sessions (the park/restore switch) ==="
curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen","messages":[{"role":"user","content":"Count from 1 to 5 slowly."}],"max_tokens":32,"temperature":0}' \
    > "$OUT/concurrent-a.json" &
CURL_A=$!
curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen","messages":[{"role":"user","content":"Name three planets and stop."}],"max_tokens":32,"temperature":0}' \
    > "$OUT/concurrent-b.json" &
CURL_B=$!
wait $CURL_A $CURL_B
python3 - "$OUT" <<'PYEOF'
import json, sys
out = sys.argv[1]
a = json.load(open(f"{out}/concurrent-a.json"))["choices"][0]["message"]["content"]
b = json.load(open(f"{out}/concurrent-b.json"))["choices"][0]["message"]["content"]
print(f"  session A: {a!r}")
print(f"  session B: {b!r}")
assert a and b, "a concurrent session produced no text"
assert "1" in a or "one" in a.lower(), f"session A text does not answer its own prompt: {a!r}"
assert any(p in b.lower() for p in ("mercury", "venus", "earth", "mars", "jupiter", "saturn")), f"session B text does not answer its own prompt: {b!r}"
print("  CONCURRENCY OK (each session answered its own prompt)")
PYEOF

echo "=== arm 5: context-limit rejection ==="
LIMIT=$(grep -o "static window [0-9]*" "$LOG" | head -1 | grep -o "[0-9]*$")
LIMIT=${LIMIT:-1152}
python3 - "$PORT" "$LIMIT" "$OUT" <<'PYEOF'
import json, sys, urllib.request, urllib.error
port, limit, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
prompt = "word " * (limit + 10)  # far beyond the window
body = json.dumps({"model": "qwen", "messages": [{"role": "user", "content": prompt}], "max_tokens": 16, "temperature": 0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
try:
    urllib.request.urlopen(req)
    print("  ERROR: oversized request was accepted")
    sys.exit(1)
except urllib.error.HTTPError as e:
    detail = e.read().decode()
    print(f"  status {e.code}: {detail[:140]}")
    assert e.code == 400, f"want 400, got {e.code}"
    assert "window" in detail or "exceeds" in detail, "wrong error body"
    open(f"{out}/context-limit.txt", "w").write(detail)
    print("  REJECTION OK (clean 400)")
PYEOF

echo "=== SMOKE COMPLETE: all five arms green ==="
