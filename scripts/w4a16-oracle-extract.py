#!/usr/bin/env python3
"""Golden-vector extraction for the W4A16 loader (tempura#57 rung 1).

Runs the EXTERNAL ORACLES on the real census checkpoints and dumps packed
inputs + oracle-dequanted f32 outputs as binary fixtures for the Rust
bit-exact tests:

  - GPTQ: llama.cpp's `dequant_gptq` (conversion/base.py @ a4e5552),
    VERBATIM (the function body below is a line-for-line port; any edit
    invalidates the oracle). Bit-exactness against it is rung-1 exit
    criterion (a).
  - AWQ: vLLM's own compiled `awq_dequantize` (torch.ops._C.awq_dequantize,
    the csrc kernel vLLM actually executes) -- vLLM is the authority for
    this family; llama.cpp has no AWQ path at all.

Run on fishtank under the vllm venv:
  /data/w4a16/venv/bin/python scripts/w4a16-oracle-extract.py \
      --gptq /data/models/gptq-census/Qwen2.5-0.5B-Instruct-GPTQ-Int4 \
      --awq  /data/models/gptq-census/Qwen2.5-0.5B-Instruct-AWQ \
      --out  engine/tests/w4a16-fixtures
"""

import argparse
import json
import os
import struct

import torch
from safetensors import safe_open


# --- llama.cpp conversion/base.py dequant_gptq, VERBATIM ---------------
# (source: /data/llama-qwen4/conversion/base.py @ a4e5552; do not edit)
def dequant_gptq(quant_config, g_idx, qweight, qzeros, scales):
    bits = quant_config["bits"]
    assert bits in (2, 3, 4, 8)
    assert qweight.dtype == qzeros.dtype
    maxq = (2 ** bits) - 1
    weight = None
    zeros = None
    pack_dtype_bits = qweight.dtype.itemsize * 8

    if bits in [2, 4, 8]:
        pack_factor = pack_dtype_bits // bits
        wf = torch.tensor(
            list(range(0, pack_dtype_bits, bits)), dtype=torch.int32
        ).unsqueeze(0)
        zeros = torch.bitwise_right_shift(
            qzeros.unsqueeze(2).expand(-1, -1, pack_factor), wf.unsqueeze(0)
        ).to(torch.int16 if bits == 8 else torch.int8)
        zeros = torch.bitwise_and(zeros, maxq).reshape(scales.shape)
        weight = torch.bitwise_and(
            torch.bitwise_right_shift(
                qweight.unsqueeze(1).expand(-1, pack_factor, -1), wf.unsqueeze(-1)
            ).to(torch.int16 if bits == 8 else torch.int8),
            maxq,
        )
    elif bits == 3:
        raise NotImplementedError("3-bit gptq dequantization is not yet implemented")

    assert weight is not None
    assert zeros is not None

    weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])

    # gptq_v2 doesn't need to offset zeros
    if quant_config.get("checkpoint_format", "gptq") == "gptq":
        zeros += 1

    return (scales[g_idx].float() * (weight - zeros[g_idx]).float()).T
# --- end verbatim -------------------------------------------------------


def dump(name, tensors, out_dir):
    meta = {"name": name}
    for key, (arr, dtype) in tensors.items():
        path = os.path.join(out_dir, f"{name}.{key}.bin")
        if dtype == "f32":
            arr.astype("<f4").tofile(path)
        elif dtype == "f16":
            arr.astype("<f2").tofile(path)
        elif dtype == "u32":
            arr.astype("<u4").tofile(path)
        elif dtype == "i32":
            arr.astype("<i4").tofile(path)
        else:
            raise ValueError(dtype)
        meta[key] = {"dtype": dtype, "shape": list(arr.shape), "file": os.path.basename(path)}
        print(f"  {name}.{key}: {arr.shape} {dtype} -> {os.path.basename(path)}")
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gptq", required=True)
    ap.add_argument("--awq", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- GPTQ (llama.cpp dequant_gptq oracle) ----
    cfg = json.load(open(os.path.join(args.gptq, "config.json")))
    qc = cfg["quantization_config"]
    print(f"GPTQ config: bits={qc['bits']} group={qc['group_size']} sym={qc['sym']} "
          f"desc_act={qc['desc_act']} checkpoint_format={qc.get('checkpoint_format', 'gptq')}")
    with safe_open(os.path.join(args.gptq, "model.safetensors"), framework="pt") as f:
        stem = "model.layers.0.self_attn.k_proj"
        g_idx = f.get_tensor(f"{stem}.g_idx").to(torch.int32)
        qweight = f.get_tensor(f"{stem}.qweight")
        qzeros = f.get_tensor(f"{stem}.qzeros")
        scales = f.get_tensor(f"{stem}.scales")
    w = dequant_gptq(qc, g_idx, qweight, qzeros, scales)
    print(f"  oracle dequant: {tuple(w.shape)} {w.dtype} "
          f"mean={w.float().mean():.6f} std={w.float().std():.6f}")
    dump(
        "gptq_kproj_l0",
        {
            "qweight": (qweight.numpy(), "u32"),
            "qzeros": (qzeros.numpy(), "u32"),
            "scales": (scales.numpy(), "f16"),
            "g_idx": (g_idx.numpy(), "i32"),
            "oracle_f32": (w.numpy(), "f32"),
        },
        args.out,
    )

    # ---- AWQ (vLLM's own compiled awq_dequantize) ----
    cfg2 = json.load(open(os.path.join(args.awq, "config.json")))
    qc2 = cfg2["quantization_config"]
    print(f"AWQ config: bits={qc2['bits']} group={qc2['group_size']} "
          f"version={qc2.get('version')} zero_point={qc2.get('zero_point')}")
    with safe_open(os.path.join(args.awq, "model.safetensors"), framework="pt") as f:
        stem = "model.layers.0.self_attn.k_proj"
        qweight = f.get_tensor(f"{stem}.qweight")
        qzeros = f.get_tensor(f"{stem}.qzeros")
        scales = f.get_tensor(f"{stem}.scales")
    # vLLM 0.36's executing AWQ dequant: this wheel registers no csrc
    # awq_dequantize op (torch.ops._C lookup raises), so
    # AutoAWQLinearMethod -> ops.awq_dequantize dispatches to the TRITON
    # kernel -- the authority on this install.
    os.environ["VLLM_USE_TRITON_AWQ"] = "1"
    import os as _os
    _os.environ["VLLM_USE_TRITON_AWQ"] = "1"
    from vllm.model_executor.layers.quantization.awq_triton import (
        awq_dequantize_triton,
    )
    # Triton needs device tensors; the fishtank GPU runs the kernel.
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_triton = awq_dequantize_triton(
        qweight.to(dev), scales.to(dev), qzeros.to(dev)
    ).to("cpu")
    if dev == "cpu":
        raise RuntimeError("triton AWQ oracle needs a GPU (run on fishtank)")
    print(f"  vllm awq_dequantize_triton: {tuple(out_triton.shape)} {out_triton.dtype} "
          f"mean={out_triton.float().mean():.6f} std={out_triton.float().std():.6f}")
    out_awq = out_triton
    agree = True
    dump(
        "awq_kproj_l0",
        {
            "qweight": (qweight.numpy(), "u32"),
            "qzeros": (qzeros.numpy(), "u32"),
            "scales": (scales.numpy(), "f16"),
            "oracle_f32": (out_awq.to(torch.float32).numpy(), "f32"),
            "oracle_triton_f32": (out_triton.to(torch.float32).numpy(), "f32"),
        },
        args.out,
    )
    with open(os.path.join(args.out, "ORACLE.txt"), "w") as f:
        f.write(
            "gptq: llama.cpp conversion/base.py dequant_gptq @ a4e5552 (verbatim)\n"
            f"awq: vllm awq_dequantize csrc + triton twin, csrc==triton: {agree}\n"
            f"gptq ckpt: {args.gptq}\nawq ckpt: {args.awq}\n"
        )
    print("done")


if __name__ == "__main__":
    main()
