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
- **Honest expectation**: the npu arm executes int4-ov weights, the
  cpu/cuda arms Q4_K_M — the ratio band (1.10) absorbs the quant-class
  delta + device numerics; bit-exactness is NOT expected across devices.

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
       --pair 'tempura/npu:tempura/cpu:1.10' \
       --pair 'tempura/npu:llama/cpu:1.10' \
       --pair 'tempura/cpu:llama/cpu:1.10' \
       --pair 'tempura/cuda:llama/cuda:1.10' \
       --pair 'tempura/cuda:tempura/cpu:1.10' \
       tempura-npu.json tempura-cpu.json tempura-cuda.json \
       llama-cpu.json llama-cuda.json
   ```
   FAIL-CLOSED: a missing member of any pairing = FAIL; records that
   disagree on git_sha/model/corpus/shape are refused; an npu record
   without artifact fields is refused.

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
