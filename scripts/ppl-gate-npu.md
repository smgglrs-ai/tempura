# The npu ppl-gate run (#26) — the cross-host procedure

The ppl gate's npu arm runs a **zeolite-compiled blob** on the **Lunar Lake
NPU** (the laptop — the only NPU host); the cpu/cuda arms want fishtank's
cores/GPU. The join is over RECORD FILES, so the arms may run on different
hosts — but every record must carry the **same git_sha** (same branch,
same commit), the same model/corpus bytes, and the same eval shape
(n_ctx / max_chunks / offset), or `ppl-gate-join` refuses them.

## The pairing model

- **GGUF** (every arm's tokenizer + identity + the cpu/cuda/llama weights):
  `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` — the same file bytes on every host.
- **Blob** (the npu arm's executed artifact): the frozen golden
  `~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob`
  (sha256 `9ad746749e66ed410da4843c671dc298e101f3dfa7b6a8884aec7208fcc7fd13`
  — the `OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov` export compiled by
  zeolite). The record's `artifact_*` fields carry this; the join refuses
  an npu record without them.
- **Corpus**: the standing wikitext-2 `wiki.test.raw` (same sha everywhere).
- **Honest expectation (MEASURED, 2026-12-29)**: the npu arm lands at
  **1.295x** the tempura/cpu ppl — NOT the same-precision class the
  standing 1.10 band assumes. Two attributed components: the int4-ov vs
  Q4_K_M weight-class delta, and the NPU pipeline's **f16-activation
  compounding** (per-step NPU-vs-CPU K/V deltas of 0.17-0.89 abs
  random-walk through the carried state: 0.89 -> 4.53 max-abs over 256
  positions, ~sqrt(n) growth; ~+0.26 avg-nll at 512-token contexts).
  The bridge itself is EXONERATED: a one-shot of the loop's carried
  state through `zeolite exec-graph` reproduces the loop's logits
  bit-exactly (see `TEMPURA_NPU_DUMP_STATE` in engine/src/npu.rs). The
  npu pairing band is therefore **calibrated to the measured class:
  1.45** (measured 1.2952 + ~12% headroom, the same headroom ratio the
  standing 1.10 gives its ~0.99 class) — it still trips on any real
  breakage (a mask/state regression moves ppl by 30%+). Bit-exactness
  is NOT expected across devices; the band is the gate.

## The two blob classes (the int4-ov original + the f16-ov export)

Two compiled blobs cover the npu arm's two precision classes:

- **int4-ov** (`~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob`, sha256
  `9ad746749e66ed410da4843c671dc298e101f3dfa7b6a8884aec7208fcc7fd13`): the
  `OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov` export (i4 weights + f16 scales).
  The DPU's weight-only-quant execution mode quantizes ACTIVATIONS per-group
  — the **1.1720x f16-activation compounding** (#26's decomposition: per-step
  present-KV deltas random-walking through the carried state). Its pairing
  band stays the calibrated **1.45**.
- **f16-ov** (`~/.cache/zeolite/qwen25-1.5b-fp16/genai/qwen-f16-genai.blob`,
  sha256 `cd3c6d757415447c5f44eada8024ed3ca1423ff9c376b784a0efb5ded45ada3d`):
  the `OpenVINO/Qwen2.5-1.5B-Instruct-fp16-ov` export (f16 weights + f16
  activations — no i4 weight mode, no activation quantization). Compiled
  through the SAME reference-compiler oracle path (byte-stable across two
  runs). This is the **f32-activation-class export of #52 rung 1**: the
  compounding term collapses (measured: the 2-chunk smoke ppl 12.3092 ->
  9.1512; the 32-chunk record and the OV-CPU decomposition on the f16-ov
  weights land in the #52 record) and the npu:cpu ratio enters the STANDING
  1.10 band — the pairing band for f16-blob records is **1.10**.

The export recipe (the fp16-ov variant): `huggingface_hub` download
`OpenVINO/Qwen2.5-1.5B-Instruct-fp16-ov` into
`~/.cache/zeolite/qwen25-1.5b-fp16/src`, then the SAME stateless+static
transform (`zeolite` repo `scripts/qwen-export.py --src <src> --dst <genai>`,
venv `~/.cache/zeolite/venvs/dsgolden`, openvino 2026.5.0), then the SAME
golden-compile protocol (`scripts/qg-oracle.sh golden`'s mem-gated
`zeolite vpux-golden <xml> <bin> -o <blob> --options ''` with the wheel
libs, compiled twice, sha-compared, frozen read-only). The blob contract is
IDENTICAL between the classes (116 args, window 1152, f32 KV IO, f32
logits) — the bridge binds both unchanged.

## Steps

1. **One commit, every host.** Push the branch; on each gate host check it
   out at the same sha. The laptop build of the npu arm:
   ```sh
   cargo build --manifest-path tools/bench-gpu/Cargo.toml --release \
       --bin bench-perplexity --bin ppl-gate-join \
       --no-default-features --features npu-intel
   ```
   (CPU-only host: `--no-default-features` or the cutile build fails.)

2. **The npu arm (laptop, mem-gated, single process):**
   ```sh
   TEMPURA_NPU_BLOB=~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob \
   target/release/bench-perplexity --engine tempura --device npu \
       --out ppl-gate-runs/<ts>/tempura-npu.json \
       <model.gguf> <wiki.test.raw>
   ```
   Host RSS ≈ blob size (1.53 GB) + BO staging; nothing else heavy on the
   laptop; one process at a time. A short determinism double-run first
   (e.g. `TEMPURA_PPL_CHUNKS=2` twice — the nll must match bit-exactly;
   the blob is deterministic per the forward-path rungs).

3. **The cpu/cuda/llama arms (fishtank)** — either via `scripts/ppl-gate.sh`
   with the standing pairings, or arm-by-arm with `--out` records.

4. **Join** on any host (pure record math):
   ```sh
   target/release/ppl-gate-join \
       --pair 'tempura/npu:tempura/cpu:1.45' \
       --pair 'tempura/npu:llama/cpu:1.45' \
       --pair 'tempura/cpu:llama/cpu:1.10' \
       --pair 'tempura/cuda:llama/cuda:1.10' \
       --pair 'tempura/cuda:tempura/cpu:1.10' \
       tempura-npu.json tempura-cpu.json tempura-cuda.json \
       llama-cpu.json llama-cuda.json
   ```
   FAIL-CLOSED: a missing member of any pairing = FAIL; records that
   disagree on git_sha/model/corpus/shape are refused; an npu record
   without artifact fields is refused. The npu bands are PER BLOB CLASS
   (see "The two blob classes" above): int4-ov records pair at the
   calibrated 1.45; f16-ov records pair at the standing 1.10.

## Single-host alternative

On the laptop alone (npu + cpu arms), `scripts/ppl-gate.sh` runs both
serially (SCHED auto: the tempura/cpu arm forces serial):
```sh
PPL_GATE_BUILD_FEATURES=npu-intel \
PPL_GATE_PAIRS='tempura/npu:tempura/cpu:1.10' \
TEMPURA_NPU_BLOB=~/.cache/zeolite/qwen25-1.5b/genai/qwen-genai.blob \
scripts/ppl-gate.sh <model.gguf> <wiki.test.raw>
```
The npu arm demands `/dev/accel/accel0` — on hosts without it the gate
fails closed (never silently skips the arm).
