#!/usr/bin/env python3
"""#57 rung 2b: marlin golden-vector extraction (vLLM 0.36.0 as the external
oracle). Fixed-seed realistic quantized weights via vLLM's own
quantize_weights, staged by vLLM's own functions, executed by vLLM's own
kernels. The output is the committed engine/tests/marlin-fixtures set.

REGENERATION IS A DELIBERATE ACT (the rung-1 w4a16-oracle-extract.py
discipline): run this on fishtank with the /data/w4a16/venv vLLM install,
review the diff, commit.

Classes:

  - GPTQ-Int4 SYM  (uint4b8)  census shape k=896 n=128 g=128 (k_proj dims)
  - GPTQ-Int4 ASYM (uint4+zp) census shape k=896 n=128 g=128
  - AWQ-Int4       (uint4+zp) census shape k=896 n=128 g=128
  - NVFP4          (fe2m1f)   k=256 n=256 g=16 + global scale (fp16 act)
  - MXFP4          (fe2m1f)   k=256 n=256 g=32 (bf16 act)

Run (fishtank):
  /data/w4a16/venv/bin/python scripts/marlin-golden-extract.py /data/w4a16/golden
"""
import json
import os
import sys
import numpy as np
import torch

from vllm._custom_ops import gptq_marlin_repack, awq_marlin_repack
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_permute_scales, marlin_zero_points, awq_to_marlin_zero_points,
    marlin_make_workspace_new, should_use_atomic_add_reduce,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    quantize_weights, gptq_quantize_weights, pack_cols, unpack_cols, awq_pack,
    gptq_pack,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    nvfp4_marlin_process_scales, nvfp4_marlin_process_global_scale,
    mxfp4_marlin_process_scales,
)
from vllm.scalar_type import scalar_types

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/w4a16/golden"
os.makedirs(OUT, exist_ok=True)
import vllm
MAN = {"vllm_version": vllm.__version__, "torch_version": torch.__version__,
       "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
       "entries": {}}

torch.manual_seed(57357)
np.random.seed(57357)
DEV = "cuda"


def save(name, t):
    assert isinstance(t, torch.Tensor), (name, type(t))
    path = os.path.join(OUT, name + ".bin")
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.uint8):
        raw = t.view(torch.uint8).cpu().numpy()
    elif t.dtype in (torch.bfloat16, torch.float16):
        raw = t.view(torch.int16).cpu().numpy()  # exact bits
    else:
        raw = t.cpu().numpy()
    raw.tofile(path)
    MAN["entries"][name] = {"shape": list(t.shape), "dtype": str(t.dtype)}


def gemm(a, b_q, s, zp, gs, qtype_id, m, n, k):
    use_atomic_add = should_use_atomic_add_reduce(
        m=m, n=n, k=k, device=a.device, dtype=a.dtype)
    ws = marlin_make_workspace_new(a.device)
    c = torch.ops._C.marlin_gemm(
        a, None, b_q, None, s, gs, zp, ws, qtype_id,
        m, n, k, use_atomic_add, False, False)
    return c, use_atomic_add


def record_c(tag, a, c, uaa):
    save(f"{tag}_a_m{a.shape[0]}", a)
    save(f"{tag}_c_m{a.shape[0]}", c)
    MAN["entries"][f"{tag}_c_m{a.shape[0]}"]["use_atomic_add"] = uaa


# ---------- GPTQ-SYM (uint4b8): census k_proj dims ----------
K, N, G = 896, 128, 128
w = torch.randn(K, N, device=DEV, dtype=torch.float16) * 0.05
w_ref, q_w, s = gptq_quantize_weights(w, scalar_types.uint4b8, G)
qw_packed = gptq_pack(q_w.int(), 4, K, N)          # checkpoint form [k/8, n]
save("gptqsym_qweight", qw_packed); save("gptqsym_scales", s)
save("gptqsym_w_ref", w_ref)
b_q = gptq_marlin_repack(b_q_weight=qw_packed, size_k=K, size_n=N, num_bits=4)
save("gptqsym_b_q_weight", b_q)
s_m = marlin_permute_scales(s=s.contiguous(), size_k=K, size_n=N, group_size=G)
save("gptqsym_b_scales", s_m)
for m in (1, 8, 64):
    a = torch.randn(m, K, device=DEV, dtype=torch.float16) * 0.1
    c, uaa = gemm(a, b_q, s_m, None, None, scalar_types.uint4b8.id, m, N, K)
    record_c("gptqsym", a, c, uaa)

# ---------- GPTQ-ASYM (uint4 + zp): census k_proj dims ----------
w_ref, q_w, s, zp = quantize_weights(w, scalar_types.uint4, G,
                                     zero_points=True)
qw_packed = gptq_pack(q_w.int(), 4, K, N)
qz_packed = pack_cols(zp.int(), 4, K // G, N)       # [k/g, n/8] checkpoint form
save("gptqasym_qweight", qw_packed); save("gptqasym_qzeros", qz_packed)
save("gptqasym_scales", s); save("gptqasym_w_ref", w_ref)
save("gptqasym_zp_unpacked", zp)
b_q = gptq_marlin_repack(b_q_weight=qw_packed, size_k=K, size_n=N, num_bits=4)
save("gptqasym_b_q_weight", b_q)
s_m = marlin_permute_scales(s=s.contiguous(), size_k=K, size_n=N, group_size=G)
save("gptqasym_b_scales", s_m)
z_m = marlin_zero_points(zp=zp.int().to(DEV), size_k=K // G, size_n=N,
                         num_bits=4)
save("gptqasym_b_zeros", z_m)
for m in (1, 8, 64):
    a = torch.randn(m, K, device=DEV, dtype=torch.float16) * 0.1
    c, uaa = gemm(a, b_q, s_m, z_m, None, scalar_types.uint4.id, m, N, K)
    record_c("gptqasym", a, c, uaa)

# ---------- AWQ (uint4 + zp, gemm-packing) ----------
q_w_awq = awq_pack(q_w.int(), 4, K, N)             # [k/2, n] uint8? -> int32
save("awq_qweight", q_w_awq)
qz_awq = awq_pack(zp.int(), 4, K // G, N)          # [k/g, n/8] int32
save("awq_qzeros", qz_awq)
save("awq_scales", s); save("awq_w_ref", w_ref)
save("awq_zp_unpacked", zp)
awq_qi = q_w_awq.view(torch.int32).contiguous() if q_w_awq.dtype == torch.uint8 \
    else q_w_awq.contiguous()
b_q = awq_marlin_repack(b_q_weight=awq_qi, size_k=K, size_n=N, num_bits=4)
save("awq_b_q_weight", b_q)
s_m = marlin_permute_scales(s=s.contiguous(), size_k=K, size_n=N, group_size=G)
save("awq_b_scales", s_m)
z_m = awq_to_marlin_zero_points(qz_awq, K // G, N, 4)
save("awq_b_zeros", z_m)
for m in (1, 8, 64):
    a = torch.randn(m, K, device=DEV, dtype=torch.float16) * 0.1
    c, uaa = gemm(a, b_q, s_m, z_m, None, scalar_types.uint4.id, m, N, K)
    record_c("awq", a, c, uaa)

# ---------- NVFP4 (weight-only, fp16 act) ----------
K4, N4, G4 = 256, 256, 16
w4 = torch.randint(0, 255, (N4, K4 // 2), dtype=torch.uint8, device=DEV)
s4 = (torch.randn(N4, K4 // G4, device=DEV, dtype=torch.float16).abs()
      * 0.05).to(torch.float8_e4m3fn)
gs4 = torch.tensor([0.5], device=DEV, dtype=torch.float32)
save("nvfp4_weight_packed", w4); save("nvfp4_weight_scale", s4)
save("nvfp4_global_scale", gs4)
qw4 = w4.view(torch.int32).T.contiguous()          # [k/8, n]
b_q4 = gptq_marlin_repack(b_q_weight=qw4, size_k=K4, size_n=N4, num_bits=4)
save("nvfp4_b_q_weight", b_q4)
s4m = marlin_permute_scales(s=s4.T.contiguous().to(torch.float16),
                            size_k=K4, size_n=N4, group_size=G4)
s4p, sf4 = nvfp4_marlin_process_scales(s4m.clone(), a_dtype=torch.float16)
save("nvfp4_b_scales", s4p)
gs4p = nvfp4_marlin_process_global_scale(gs4, torch.float16) / sf4
save("nvfp4_b_global_scale", gs4p)
MAN["entries"]["nvfp4_scale_factor"] = {"value": float(sf4)}
for m in (1, 8, 64):
    a = torch.randn(m, K4, device=DEV, dtype=torch.float16) * 0.1
    c, uaa = gemm(a, b_q4, s4p, None, gs4p, scalar_types.float4_e2m1f.id,
                  m, N4, K4)
    record_c("nvfp4", a, c, uaa)

# ---------- MXFP4 (weight-only, bf16 act) ----------
GM = 32
sM = torch.randint(125, 133, (N4, K4 // GM), dtype=torch.uint8, device=DEV
                   ).view(torch.float8_e8m0fnu)
save("mxfp4_weight_packed", w4)
save("mxfp4_weight_scale", sM)
save("mxfp4_b_q_weight", b_q4)
sMm = marlin_permute_scales(s=sM.T.contiguous().to(torch.bfloat16),
                            size_k=K4, size_n=N4, group_size=GM)
sMp = mxfp4_marlin_process_scales(sMm)
save("mxfp4_b_scales", sMp)
for m in (1, 8, 64):
    a = torch.randn(m, K4, device=DEV, dtype=torch.bfloat16) * 0.1
    c, uaa = gemm(a, b_q4, sMp, None, None, scalar_types.float4_e2m1f.id,
                  m, N4, K4)
    record_c("mxfp4", a, c, uaa)

with open(os.path.join(OUT, "manifest.json"), "w") as f:
    json.dump(MAN, f, indent=1)
print("golden entries:", len(MAN["entries"]))
print("device:", MAN["device"], "vllm", MAN["vllm_version"], "cuda",
      MAN["cuda"])
