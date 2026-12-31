#!/usr/bin/env python3
"""LFM2.5 OV-CPU probe (the #52 npu-ov-cpu-probe form, LFM arm): the
reproduced genai stateless IR driven through OpenVINO CPU with the
stateless convention (rolling window, right-anchored mask, absolute
positions, verbatim conv-state feedback) — isolates the CONVENTION
from the NPU exec and from the weights (genai-CPU already proved the
artifact coherent on the stateful form).

usage: lfm-ov-cpu-probe.py [n_chunks]   (env: TEMPURA_LFM_XML/BIN/TOKENS)
"""
import os
import sys
import time

import numpy as np
import openvino as ov

XML = os.environ.get(
    "TEMPURA_LFM_XML",
    "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/genai/openvino_model.xml",
)
BIN = os.environ.get(
    "TEMPURA_LFM_BIN",
    "/home/fdupont/.cache/zeolite/lfm25-1.2b/repro-b/genai/openvino_model.bin",
)
TOKENS = os.environ.get(
    "TEMPURA_LFM_TOKENS", "/tmp/opencode/lfm-arm/corpus-tokens.txt"
)

N_CTX = int(os.environ.get("TEMPURA_LFM_NCTX", "64"))
N_CHUNKS = int(sys.argv[1]) if len(sys.argv) > 1 else 2

tokens = [int(x) for x in open(TOKENS).read().split()]
core = ov.Core()
model = core.read_model(XML, BIN)
compiled = core.compile_model(model, "CPU")


def token_lp(logits, tok):
    logits = logits.reshape(-1)
    m = logits.max()
    sum_exp = np.exp(logits - m).astype(np.float64).sum()
    return float(logits[tok] - m) - np.log(sum_exp)


inputs = {i.get_node().get_friendly_name(): i for i in compiled.inputs}
out_names = [o.get_node().get_friendly_name() for o in compiled.outputs]
out_idx = {n: i for i, n in enumerate(out_names)}

in_ids, in_mask, in_pos = "input_ids", "attention_mask", "position_ids"
logits_name = [n for n in out_names if n.startswith("Result_")][0]
logits_idx = out_idx[logits_name]


def kv_key(n):
    parts = n.split(".")
    return int(parts[1]), 0 if parts[2] == "key" else 1


past_names = sorted(
    [n for n in inputs if n.startswith("past_key_values.")], key=kv_key
)
pres_names = sorted(
    [n for n in out_names if n.startswith("present.")], key=kv_key
)
conv_past_names = sorted(
    [n for n in inputs if n.startswith("cache_params.past.conv.")]
)
conv_pres_names = sorted(
    [n for n in out_names if n.startswith("cache_params.present.conv.")]
)
assert len(past_names) == len(pres_names) == 12, (len(past_names), len(pres_names))
assert len(conv_past_names) == len(conv_pres_names) == 10, (
    len(conv_past_names),
    len(conv_pres_names),
)
pres_idx = [out_idx[n] for n in pres_names]
conv_pres_idx = [out_idx[n] for n in conv_pres_names]

window = int(inputs[in_mask].shape[-1])
print(
    f"window={window} attn_layers={len(past_names)//2} "
    f"conv_layers={len(conv_past_names)} chunks={N_CHUNKS}"
)

req = compiled.create_infer_request()
nll = 0.0
count = 0
first = N_CTX // 2
t0 = time.time()
for c in range(N_CHUNKS):
    chunk = tokens[c * N_CTX : (c + 1) * N_CTX]
    past = {n: np.zeros(inputs[n].shape, dtype=np.float32) for n in past_names}
    conv_past = {
        n: np.zeros(inputs[n].shape, dtype=np.float32) for n in conv_past_names
    }
    for p in range(N_CTX - 1):
        mask = np.zeros((1, window), dtype=np.int64)
        mask[0, window - 1 - p :] = 1
        feed = {
            in_ids: np.array([[chunk[p]]], dtype=np.int64),
            in_pos: np.array([[p]], dtype=np.int64),
            in_mask: mask,
        }
        feed.update(past)
        feed.update(conv_past)
        req.infer(feed)
        if p >= first - 1:
            logits = req.get_output_tensor(logits_idx).data.astype(np.float32)
            if c == 0 and first <= p < first + 25:
                flat = logits.reshape(-1)
                idx = np.argsort(-flat)[:5]
                print(
                    f"  [dbg] chunk0 pos {p}: target={chunk[p+1]} "
                    f"lp={token_lp(flat, chunk[p+1]):.6f} "
                    f"top5={[(int(i), float(flat[i])) for i in idx]}"
                )
            if p >= first:
                nll += -token_lp(logits, chunk[p + 1])
                count += 1
        for pn, qi in zip(past_names, pres_idx):
            present = req.get_output_tensor(qi).data
            past[pn][:, :, :, :] = present[:, :, 1:, :]
        for pn, qi in zip(conv_past_names, conv_pres_idx):
            conv_past[pn][:] = req.get_output_tensor(qi).data
    print(f"  chunk {c+1}/{N_CHUNKS} done ({time.time()-t0:.0f}s, nll {nll:.4f}/{count})")

print(
    f"OV-CPU (LFM stateless, #26 convention): nll {nll:.10f} count {count} "
    f"ppl {np.exp(nll/count):.6f} ({time.time()-t0:.0f}s)"
)
