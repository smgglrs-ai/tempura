#!/usr/bin/env bash
# ROUND 30 CLOSE-OUT — composed-serving TTFT / decode tok-s vs the
# monolithic server, on the three GB10s (rank 0 + 9b99 HTTP, workers on
# a772 + d33b), X925-pinned, c=1 (TP v1 serves single-session-per-step).
#
# Both arms stream /v1/chat/completions (enable_thinking:false — the
# gate's discipline; the monolithic /v1/completions IGNORES `stream`,
# so completions cannot give a symmetric TTFT): TTFT = time to the
# first SSE content chunk, decode tok/s = (chunks-1) / (total - TTFT).
# Shapes: ~16-token prompt (the ep_gate TOK=16 class) and a ~530-token
# prompt (two full m=256 prefill chunks). MAX_TOKENS decode steps,
# N=3 runs per shape per arm, medians reported. Both arms pin the f32-KV
# storage class (TEMPURA_CPU_KV_F32=1 on mono; the composed engine
# clears use_f16_kv itself) — the r30 gate discipline.
#
# Runs ON 9b99. Env: W, MODEL, MAX_TOKENS, RUNS, PORT_BASE, KEEP=1,
# ARM=mono|composed|both. Builds are NOT done here (run after a
# `RUSTUP_TOOLCHAIN=nightly-2026-04-03 cargo build -p tempura
# --features nixl,uverbs --release` on all three nodes — the aarch64
# exception #58; the repo's rust-toolchain.toml pins stable 1.101.0).
# STANDING BAN: no DeepSeek anywhere in this gate.
set -uo pipefail
PIN=${PIN:-taskset -c 5-9,15-19}
W=${W:-$HOME/Code/github.com/smgglrs-ai/tempura-r30close}
cd "$W"
NIXL_PREFIX="${NIXL_PREFIX:-$HOME/.local/nixl152}"
export NIXL_PREFIX
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib:$HOME/.local/ucx123ib/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="${NIXL_PLUGIN_DIR:-$NIXL_PREFIX/lib64/plugins}"
RENV="export NIXL_PREFIX=$NIXL_PREFIX LD_LIBRARY_PATH=$NIXL_PREFIX/lib64:$HOME/.local/ucx123/lib:$HOME/.local/ucx123ib/lib NIXL_PLUGIN_DIR=$NIXL_PREFIX/lib64/plugins"
MODEL=${MODEL:-$HOME/models/qwen4/model.gguf}
R1=${R1:-gx10-a772.local}
R2=${R2:-gx10-d33b.local}
MY_IP=${MY_IP:-192.168.1.91}
BIN="$W/target/release/tempura"
PORT_BASE="${PORT_BASE:-9860}"
MONO_PORT=$((PORT_BASE + 0))
TP_PORT=$((PORT_BASE + 1))
COORD_PORT=$((PORT_BASE + 10))
CTRL_PORT=$((PORT_BASE + 11))
MAX_TOKENS="${MAX_TOKENS:-32}"
RUNS="${RUNS:-3}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
ARM="${ARM:-both}"
OUT_DIR=$(mktemp -d /tmp/opencode/r30-meas.XXXXXX)
mkdir -p /tmp/opencode
echo "out: $OUT_DIR"

PIDS=()
cleanup() {
    kill "${PIDS[@]:-}" 2>/dev/null || true
    # scoped to THIS run's coord/ctrl ports — never a name-only pkill
    ssh $R1 "pkill -f 'tp-rank 1.*:$COORD_PORT' 2>/dev/null" || true
    ssh $R2 "pkill -f 'tp-rank 2.*:$COORD_PORT' 2>/dev/null" || true
}
trap cleanup EXIT

wait_ready() {
    for _ in $(seq 1 900); do
        curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && return 0
        sleep 1
    done
    echo "FAIL: server on port $1 never became healthy"; return 1
}

# ---- the probe: streaming CHAT, TTFT + decode tok/s ------------------
PROBE=$(mktemp /tmp/opencode/r30-probe.XXXXXX.py)
cat > "$PROBE" <<'EOF'
import json, sys, time, urllib.request
port, prompt_file, max_tokens = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
prompt = open(prompt_file).read()

# prompt token count via /tokenize (content -> tokens[])
ntok = None
try:
    body = json.dumps({"model": "tp", "content": prompt}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        ntok = len(json.load(r)["tokens"])
except Exception as e:
    print(f"# tokenize failed: {e}", file=sys.stderr)

body = json.dumps({"model": "tp",
                   "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "temperature": 0.0, "seed": 42,
                   "stream": True, "enable_thinking": False}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
ttft = None; chunks = 0
with urllib.request.urlopen(req, timeout=3600) as r:
    for line in r:
        if not line.startswith(b"data: ") or b"[DONE]" in line:
            continue
        d = json.loads(line[6:])
        ch = (d.get("choices") or [{}])[0]
        delta = ch.get("delta") or {}
        txt = delta.get("content") or ch.get("message", {}).get("content") or ""
        if txt:
            if ttft is None:
                ttft = time.perf_counter() - t0
            chunks += 1
total = time.perf_counter() - t0
if ttft is None:
    print(json.dumps({"error": "no content chunks"})); sys.exit(1)
print(json.dumps({"ttft_s": round(ttft, 4), "total_s": round(total, 4),
                  "chunks": chunks, "prompt_tokens": ntok}))
EOF

SHORT_PROMPT="The capital of France is"
LONG_PROMPT=$(python3 - <<'EOF'
base = ("The history of artificial intelligence began in antiquity, with myths, "
        "stories and rumours of artificial beings endowed with intelligence or "
        "consciousness by master craftsmers. ")
print((base * 14).strip())
EOF
)
echo "$SHORT_PROMPT" > "$OUT_DIR/prompt_short.txt"
echo "$LONG_PROMPT" > "$OUT_DIR/prompt_long.txt"

measure() { # $1 port, $2 label
    local port=$1 label=$2 f
    for shape in short long; do
        f="$OUT_DIR/prompt_$shape.txt"
        for i in $(seq 1 "$RUNS"); do
            python3 "$PROBE" "$port" "$f" "$MAX_TOKENS" 2>>"$OUT_DIR/${label}_probe.err" \
                | tee -a "$OUT_DIR/${label}_${shape}.jsonl"
        done
    done
}

medians() { # $1 label
    python3 - "$1" "$OUT_DIR" <<'EOF'
import json, statistics, sys
label, outdir = sys.argv[1], sys.argv[2]
for shape in ("short", "long"):
    rows = [json.loads(l) for l in open(f"{outdir}/{label}_{shape}.jsonl")]
    toks = rows[0].get("prompt_tokens")
    ttfts = [r["ttft_s"] for r in rows]
    tps = [(r["chunks"] - 1) / (r["total_s"] - r["ttft_s"]) for r in rows if r["chunks"] > 1]
    pt = f" (~{toks} prompt tokens)" if toks else ""
    print(f"  {label:9s} {shape:5s}{pt}: TTFT med {statistics.median(ttfts):7.3f} s "
          f"(runs {', '.join(f'{t:.3f}' for t in ttfts)}), "
          f"decode med {statistics.median(tps):6.2f} tok/s "
          f"(runs {', '.join(f'{t:.2f}' for t in tps)})")
EOF
}

if [ "$ARM" = mono ] || [ "$ARM" = both ]; then
    echo "== MONO arm (9b99 alone, f32 KV pinned) =="
    TEMPURA_CPU_KV_F32=1 $PIN "$BIN" serve --model "$MODEL" --port "$MONO_PORT" \
        --max-seq-len "$MAX_SEQ_LEN" --device cpu > "$OUT_DIR/mono.log" 2>&1 &
    PIDS+=($!)
    wait_ready "$MONO_PORT" || { tail -n 5 "$OUT_DIR/mono.log"; exit 1; }
    measure "$MONO_PORT" mono
    medians mono
    kill "${PIDS[@]}" 2>/dev/null; PIDS=(); wait 2>/dev/null
    sleep 5   # let the ~33-GiB mono footprint drain before the composed arm
fi

if [ "$ARM" = composed ] || [ "$ARM" = both ]; then
    echo "== COMPOSED arm (rank0 9b99 + workers a772/d33b) =="
    TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 \
        $PIN "$BIN" serve --model "$HOME/models/qwen4/eptp/shard0.gguf" --port "$TP_PORT" \
        --max-seq-len "$MAX_SEQ_LEN" --device cpu \
        --tp-world 3 --tp-rank 0 --tp-coord "$MY_IP:$COORD_PORT" --tp-ctrl "$MY_IP:$CTRL_PORT" \
        > "$OUT_DIR/rank0.log" 2>&1 &
    PIDS+=($!)
    for _ in $(seq 1 240); do
        grep -q "TP-COORD-LISTENING" "$OUT_DIR/rank0.log" 2>/dev/null && break
        sleep 1
    done
    grep -q "TP-COORD-LISTENING" "$OUT_DIR/rank0.log" || { cat "$OUT_DIR/rank0.log"; exit 1; }
    ssh $R1 "$RENV && cd \"$W\" && TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 $PIN \"$BIN\" serve --model $HOME/models/qwen4/eptp/shard1.gguf --max-seq-len $MAX_SEQ_LEN --device cpu --tp-world 3 --tp-rank 1 --tp-coord $MY_IP:$COORD_PORT --tp-ctrl $MY_IP:$CTRL_PORT" > "$OUT_DIR/rank1.log" 2>&1 &
    PIDS+=($!)
    ssh $R2 "$RENV && cd \"$W\" && TEMPURA_RING_SUCC_DEV=mlx5_0 TEMPURA_RING_PRED_DEV=mlx5_1 $PIN \"$BIN\" serve --model $HOME/models/qwen4/eptp/shard2.gguf --max-seq-len $MAX_SEQ_LEN --device cpu --tp-world 3 --tp-rank 2 --tp-coord $MY_IP:$COORD_PORT --tp-ctrl $MY_IP:$CTRL_PORT" > "$OUT_DIR/rank2.log" 2>&1 &
    PIDS+=($!)
    wait_ready "$TP_PORT" || { tail -n 20 "$OUT_DIR"/rank*.log; exit 1; }
    measure "$TP_PORT" composed
    medians composed
fi

echo "R30-SERVING-MEASURE DONE (raw: $OUT_DIR)"
