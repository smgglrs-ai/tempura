#!/usr/bin/env python3
import os
"""OV-CPU ppl probe (#26 diagnosis): the SAME int4-ov IR the npu arm
executes, driven through OpenVINO CPU with the SAME stateless-KV
convention (rolling window, right-anchored mask, absolute positions)
and the SAME scoring protocol as engine::eval::perplexity
(token_logprob's exact f32-max / f32-exp / f64-sum log-softmax,
positions [n_ctx/2, n_ctx-2] per 512-token chunk, fresh context per
chunk). Isolates the BRIDGE from the WEIGHTS.
"""
import sys
import time

import numpy as np
import openvino as ov

XML = os.environ.get("TEMPURA_OV_XML", "/home/fdupont/.cache/zeolite/qwen25-1.5b/genai/openvino_model.xml")
BIN = os.environ.get("TEMPURA_OV_BIN", "/home/fdupont/.cache/zeolite/qwen25-1.5b/genai/openvino_model.bin")
TOKENS = os.environ.get("TEMPURA_OV_TOKENS", "/tmp/opencode/npu-arm/corpus-tokens.txt")

N_CTX = int(os.environ.get("TEMPURA_OV_NCTX", "64"))
N_CHUNKS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
ONESHOT = os.environ.get("TEMPURA_OV_ONESHOT", "")  # <pos>: dump the full input set there, then exit

tokens = [int(x) for x in open(TOKENS).read().split()]
core = ov.Core()
model = core.read_model(XML, BIN)
compiled = core.compile_model(model, "CPU")


def token_lp(logits, tok):
    # engine/src/eval.rs token_logprob, replicated exactly
    logits = logits.reshape(-1)
    m = logits.max()
    sum_exp = np.exp(logits - m).astype(np.float64).sum()
    return float(logits[tok] - m) - np.log(sum_exp)


inputs = {i.get_node().get_friendly_name(): i for i in compiled.inputs}
out_names = [o.get_node().get_friendly_name() for o in compiled.outputs]
out_idx = {n: i for i, n in enumerate(out_names)}
outputs = {n: None for n in out_names}
in_ids = "input_ids"
in_mask = "attention_mask"
in_pos = "position_ids"
logits_name = [n for n in out_names if n == "Result_31937"][0]
logits_idx = out_idx[logits_name]


def kv_key(n):
    parts = n.split(".")
    return int(parts[1]), 0 if parts[2] == "key" else 1


past_names = sorted([n for n in inputs if n.startswith("past_key_values.")], key=kv_key)
pres_names = sorted([n for n in out_names if n.startswith("present.")], key=kv_key)
assert len(past_names) == len(pres_names) == 56, (len(past_names), len(pres_names))
pres_idx = [out_idx[n] for n in pres_names]

window = int(inputs[in_mask].shape[-1])
print(f"window={window} layers={len(past_names)//2} chunks={N_CHUNKS}")

import os

req = compiled.create_infer_request()
nll = 0.0
count = 0
first = N_CTX // 2
t0 = time.time()
ONESHOT_DIR = os.environ.get("TEMPURA_OV_ONESHOT_DIR", "/tmp/opencode/npu-arm/oneshot")
for c in range(N_CHUNKS):
    chunk = tokens[c * N_CTX : (c + 1) * N_CTX]
    past = {n: np.zeros(inputs[n].shape, dtype=np.float32) for n in past_names}
    for p in range(N_CTX - 1):
        if c == 0 and ONESHOT != "" and p == int(ONESHOT):
            os.makedirs(ONESHOT_DIR, exist_ok=True)
            mask = np.zeros((1, window), dtype=np.int64)
            mask[0, window - 1 - p :] = 1
            feed = {
                in_ids: np.array([[chunk[p]]], dtype=np.int64),
                in_pos: np.array([[p]], dtype=np.int64),
                in_mask: mask,
            }
            feed.update(past)
            req.infer(feed)
            logits = req.get_output_tensor(logits_idx).data.astype(np.float32)
            np.save(f"{ONESHOT_DIR}/ov_logits.npy", logits)
            for k, qn in enumerate(pres_names):
                np.save(f"{ONESHOT_DIR}/ov_present_{k}.npy", req.get_output_tensor(out_idx[qn]).data)
                if k < 2:
                    print(f"  present[{qn}] stats: mean {req.get_output_tensor(out_idx[qn]).data.mean():.6f}")
            # the blob's INPUT arg order: ids, mask, pos, then past
            # layer-major key-first (verified against the blob's arg table)
            np.array([[chunk[p]]], dtype=np.int64).tofile(f"{ONESHOT_DIR}/input0.bin")
            mask.tofile(f"{ONESHOT_DIR}/input1.bin")
            np.array([[p]], dtype=np.int64).tofile(f"{ONESHOT_DIR}/input2.bin")
            for k, pn in enumerate(past_names):
                past[pn].tofile(f"{ONESHOT_DIR}/input{k+3}.bin")
            print(f"oneshot inputs + OV logits dumped at pos {p} -> {ONESHOT_DIR}")
            sys.exit(0)
        mask = np.zeros((1, window), dtype=np.int64)
        mask[0, window - 1 - p :] = 1
        feed = {
            in_ids: np.array([[chunk[p]]], dtype=np.int64),
            in_pos: np.array([[p]], dtype=np.int64),
            in_mask: mask,
        }
        feed.update(past)
        req.infer(feed)
        if p >= first - 1:
            logits = req.get_output_tensor(logits_idx).data.astype(np.float32)
            if c == 0 and first <= p < first + 25:
                flat = logits.reshape(-1)
                idx = np.argsort(-flat)[:5]
                print(
                    f"  [dbg] chunk0 pos {p}: target={chunk[p+1]} lp={token_lp(flat, chunk[p+1]):.6f} "
                    f"top5={[(int(i), float(flat[i])) for i in idx]}"
                )
            if p >= first:
                nll += -token_lp(logits, chunk[p + 1])
                count += 1
        for pn, qi in zip(past_names, pres_idx):
            present = req.get_output_tensor(qi).data
            past[pn][:, :, :, :] = present[:, :, 1:, :]
    print(f"  chunk {c+1}/{N_CHUNKS} done ({time.time()-t0:.0f}s, nll {nll:.4f}/{count})")

print(f"OV-CPU: nll {nll:.10f} count {count} ppl {np.exp(nll/count):.6f} ({time.time()-t0:.0f}s)")
