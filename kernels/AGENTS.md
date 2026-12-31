# GPU Kernels (cuda-oxide)

Build recipes and load-bearing quirks for the cuda-oxide kernel crates. This file is loaded automatically when working under kernels/.

The workspace deps pin the org FORK: `smgglrs-ai/cuda-oxide` git dep @
tag `v2026.12-capture` (org #10 R2, 2026-12-30) — upstream main plus
the capture-tolerance patches (v2+v3), the load-bearing fix for the
deferred-free/capture races; the tracked patch file is retired (the
tag IS the patch). The local checkout at
`~/Code/github.com/NVLabs/cuda-oxide` (fork remote, branch
`capture-tolerance` == the tag's tree) remains the workstation clone
for backend `.so` builds and PTX regeneration — keep it AT the tag's
commit when building.
(The 2026-10-29 switch from the old fork was about the codegen
backend: no tempura kernel used the fork-only features — mma.sync,
invariant.load, multi-output ptx_asm — and upstream had gained
libm-to-libdevice, u64 cooperative groups, and #[nounroll].)
**Adopted v0.5.0 (32b93c104) 2026-12-02** (branch `oxadopt-v2`, 13
commits past the b9e9c240c baseline): backend .so rebuilt on both hosts
(cross-host md5-identical), all oxide PTX regenerated — the pp128
fingerprint held EXACTLY (170541132943326, det=OK), so the adoption is
output-neutral/silent. #1841's small-array auto-unroll is a no-op on all
tempura oxide kernels (byte-identical PTX under
CUDA_OXIDE_NO_AUTO_UNROLL=1). See docs/status 2026-12-02d for the round,
including the #1891/#1892 #[verify]-grammar scoping (greedy_argmax +
kpar8_db ports are the recorded Lean candidates).
**Adopted 32ad24eed 2026-12-04** (branch `rustpure`, 4 commits past
32b93c104: #1917 Lean CFG soundness — exact lossless uniform branch
keys; #1918 mir-lower pointer-cast/field_addr miscompile fixes):
backend .so + CudaOxide Lean lib rebuilt on fishtank, all four oxide
crates re-PTX'd — BOTH fingerprints held EXACTLY (decode
203820431232949, prefill 170541132943326, det=OK), engine cutile
276/276, sanitizer-gate FULL PASS (moe-only allowlist). Output-neutral.
See docs/status 2026-12-04.
**Adopted 4f3dfdba4 2026-12-09** (branch `oxadopt3`, 12 commits past
32ad24eed; the relevant new: #1946 Lean tactic fix — strip word
wraparound before product probes + heartbeat-timeout rethrow; #1937
cutile reusable-kernel reorg + an FP16 split-K GEMM example): backend
.so rebuilt on both hosts (cross-host md5-identical
9ca515f7ccf0f59361e0418f4c66d950), CudaOxide Lean lib CLEANLY
rebuilt (rm -rf .lake; 29 jobs), all six oxide crates re-PTX'd with
the inline lean-verifier green at the recorded counts (quantize 6/3,
argmax 5, db 30, db_mbar 30, db_batch 186) — BOTH fingerprints held
EXACTLY (decode 203820431232949, prefill 170541132943326, det=OK),
probes rc=0, engine cutile 367/367, sanitizer-gate FULL PASS
(moe-only allowlist). Output-neutral. The capture-tolerance patch
(v2+v3) applies CLEANLY at 4f3dfdba4 (byte-identical working trees
on both hosts; `git apply --check` verified from pristine — no
regeneration needed). The moe twin RE-TRIED on the #1946 lib: FAILS
with the SAME five-error signature — the packed-read/clamp goals are
genuine omega counterexamples (missing mono links), not the probe
hangs #1946 fixed; boundary current as of lib 4f3dfdba4. See
docs/status 2026-12-09c.

**`cargo oxide build` uses a
cached backend `.so` from `~/.cargo/cuda-oxide/`** — point it at the local
upstream build:

```sh
# Build the codegen backend from upstream (once, or after upstream changes)
cd ~/Code/github.com/NVLabs/cuda-oxide/cuda-oxide/crates/rustc-codegen-cuda
T=~/.rustup/toolchains/1.99.1-x86_64-unknown-linux-gnu
PATH=$T/bin:$PATH LD_LIBRARY_PATH=$T/lib RUSTC_BOOTSTRAP=1 $T/bin/cargo build --release
# PATH must put the toolchain's bin first -- see the E0463 note in the
# cargo oxide build section below (distro /usr/bin/rustc shadows it).

# Set this in every shell that runs cargo oxide build
export CUDA_OXIDE_BACKEND=~/Code/github.com/NVLabs/cuda-oxide/cuda-oxide/crates/rustc-codegen-cuda/target/release/librustc_codegen_cuda.so
```

The UPSTREAM backend (`cuda-oxide/cuda-oxide/crates/rustc-codegen-cuda`) is
required for oxide-decode-attn (ex2_approx_f32) and the dp4a crates. Its
current build links the **1.99.1** toolchain's rustc driver (the upstream
tree pins channel "1.99.1"), and `cargo oxide` passes `-Z codegen-backend`,
which stable rejects — so:

```sh
export CUDA_OXIDE_BACKEND=~/Code/github.com/NVLabs/cuda-oxide/cuda-oxide/crates/rustc-codegen-cuda/target/release/librustc_codegen_cuda.so
T=~/.rustup/toolchains/1.99.1-x86_64-unknown-linux-gnu
export LD_LIBRARY_PATH=$T/lib:$LD_LIBRARY_PATH
PATH=$T/bin:$PATH RUSTC_BOOTSTRAP=1 RUSTUP_TOOLCHAIN=1.99.1 cargo oxide build
# If the backend .so is rebuilt from a different toolchain, match
# LD_LIBRARY_PATH/RUSTUP_TOOLCHAIN to that toolchain (the .so dlopens a
# versioned librustc_driver-*.so).
# PATH=$T/bin FIRST is load-bearing: with LD_LIBRARY_PATH set to the
# toolchain's lib, rustc MUST be that same toolchain's rustc. If /usr/bin/rustc
# (distro build) shadows it, every rustc_private crate fails E0463 ("can't
# find crate for rustc_driver") because the distro rustc loads the mismatched
# librustc_driver .so. Same applies to building the backend itself
# (2026-11-10, found when rebuilding after the upstream pull).
```

Build and benchmark GPU kernels:

```sh
# cuTile kernels (standard cargo build — JIT compiled at runtime)
cargo build -p tempura-bench-gpu --release --bin bench-real-model

# oxide hand-optimized GEMV kernels (require cargo oxide build)
# Build all oxide GEMV crates:
for crate in oxide-gemv oxide-gemv-q4k oxide-gemv-q6k oxide-decode-attn; do
  cd tools/$crate && cargo oxide build && cd ../..
done

# Copy PTX to build output directories:
for d in target/release/build/tempura-kernels-*/out; do
  cp tools/oxide-gemv/oxide_gemv.ptx       $d/oxide_q2_gemv.ptx  2>/dev/null
  cp tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx $d/oxide_q4k_gemv.ptx 2>/dev/null
  cp tools/oxide-gemv-q6k/oxide_gemv_q6k.ptx $d/oxide_q6k_gemv.ptx 2>/dev/null
  cp tools/oxide-decode-attn/oxide_decode_attn.ptx $d/oxide_decode_attn.ptx 2>/dev/null
done

# mxf4-gemv (MXFP4 tensor-core GEMM cubin): DIFFERENT recipe from the crates
# above — upstream backend (nested tree), cutlass-mlir device backend, and the
# managed CUTLASS compiler. The cubin is include_bytes!()d by tempura-kernels,
# so a normal cargo build picks it up after this step.
#
# WARNING (2026-10-28 stale-cubin incident): any change to
# tools/mxf4-gemv/src/main.rs MUST be followed by this rebuild AND a commit
# of the regenerated mxf4_gemv.cubin in the SAME commit. The standalone
# `mxf4-gemv` binary compiles from source and will pass while the engine
# runs the checked-in binary -- a stale cubin shipped the pre-fix
# accumulator store mapping for a day and produced allocation-history-
# dependent garbage prefill outputs. Regression test: bench-decode-ops
# "mxfp4 quant+gemm composition" (bit-exact, real quant scales, padded m).
cd tools/mxf4-gemv
export CUDA_OXIDE_BACKEND=~/Code/github.com/NVLabs/cuda-oxide/cuda-oxide/crates/rustc-codegen-cuda/target/release/librustc_codegen_cuda.so
export CUDA_OXIDE_CUTLASS_COMPILER=~/.cargo/cuda-oxide/toolchains/cutlass/4.7.0/x86_64-cu13/lib/libCutlassCompiler.so
export LD_LIBRARY_PATH=~/.rustup/toolchains/1.99.1-x86_64-unknown-linux-gnu/lib:$LD_LIBRARY_PATH
RUSTC_BOOTSTRAP=1 RUSTUP_TOOLCHAIN=1.99.1 CUDA_OXIDE_DEVICE_BACKEND=cutlass-mlir \
  cargo oxide build --arch sm_120a
# The standalone binary validates the kernel against a random-data CPU
# reference (uniform-data tests cannot catch fragment-mapping bugs) across
# all shapes incl. the engine's (128, 4096, 4096):
LD_LIBRARY_PATH=~/.rustup/toolchains/nightly-2026-10-11-x86_64-unknown-linux-gnu/lib:$LD_LIBRARY_PATH \
  ./target/release/mxf4-gemv

# From the laptop, scripts/gpu-remote.sh runs all of this on the GPU host:
#   scripts/gpu-remote.sh oxide
#   scripts/gpu-remote.sh bench real-model Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf

# Benchmark (oxide-gemv feature already in tools/bench-gpu/Cargo.toml):
cargo run --manifest-path tools/bench-gpu/Cargo.toml --release \
  --bin bench-real-model -- /path/to/model.gguf
```

Current results (RTX 5090, see `bench-gpu-rtx5090.json`):
- Llama-3.1-8B Q4K single-sequence: **171 tok/s decode**, ITL 5.83 ms
      (1.22x gap vs llama.cpp 209 tok/s; outputs verified NaN-free +
      deterministic, 2026-10-27 post-fix. A 2026-10-28 retraction (outputs
      numerically wrong vs CPU/llama.cpp) was resolved the same day: the
      sm_120 PTX shuffle-encoding bug -- see open work's fixed item.
      bench-quality now shows 100% argmax agreement vs the CPU reference,
      64/64 identical tokens free-running. 2026-10-28 fused-silu raw-format
      port: 134 -> 140 tok/s; lm_head GEMV BK=128 -> 512 (709 -> 1475 GB/s):
      140 -> 171 tok/s; 2026-10-29 the register-exchange rewrite of the
      sm120 q6k kernel fixed the kb=16 residual and made it default-ON
      (169 tok/s); 2026-10-29 the lm_head upload switched from dequantized
      f32 (2.1GB read per token) to the GGUF's native Q6_K via the kpar
      GEMV: 204 tok/s, ITL 4.89 ms, bench-quality teacher-forced PASS 90.6%
      unchanged, +1.3GB VRAM; 2026-10-29 the dual-block direct-load q6k
      variant (no cp.async/barriers, 2x MLP, L2 prefetch) closed the q6k
      down_proj bandwidth gap: 196 -> 204 tok/s, bitwise-identical logits;
      the Q6K v_proj moved to the kpar path (206) and cuGraphUpload after
      instantiation removed the 122-139us serialized launch cost:
      210 tok/s; 2026-10-29 the fused RMSNorm (3 kernels -> 1, 195 -> 65
      graph nodes): **217 tok/s -- BEATING llama.cpp (ref 209)**, ITL
      4.61 ms, teacher-forced PASS 89.1%)
- Llama-3.1-8B Q4K prefill: **7700 tok/s pp128**, TTFT P50 16.5 ms
      (BEATING llama.cpp 7335 by 1.05x; logits det=OK, NaN-free; A/B numerics vs
      exact-dequant max |logit| rel 0.1331 -- the MXFP4 band including the
      Q6K->MXFP4 down_proj double-quantization (lossier than the Q4K path's
      0.1015; bench-quality teacher-forced PASS 89.1%, all mismatches
      near-ties). 2026-10-28 stack: on-device attention (408 -> 815) +
      scratch RoPE with a cos/sin cache (815 -> 1305) + pooled prefill
      norms/adds/SiLU (1305 -> 1365) + Q6K down_proj via MXFP4
      (1365 -> 5126, nsys-driven) + flash BR=16 tile tuning (5126 -> 5485,
      bitwise-neutral) + lm_head BK=512 + last-row d2d (5485 -> 5816).
      Kernel-level verification bitwise-exact
      vs the CPU causal reference for the attention/RoPE/norm paths, see
      open work's prefill item. Decode at 171 tok/s)
- Llama-3.1-8B Q4K batch decode (2026-10-27, post-store-mapping-fix, NO
      bisect switches; verified = NaN scan every step + final-step
      fingerprints + fresh-cache replay bitwise identical; every M>=2
      fingerprint re-baselined this day — earlier MXFP4 batch outputs were
      computed with the broken accumulator store mapping and retracted):
      **M=1 198, M=2 244, M=4 407, M=5 466, M=8 606, M=16 796 tok/s**
      (re-baselined 2026-10-29 after the lm_head upload switched from
      dequantized f32 to the GGUF's native Q6_K + an MXFP4 tiled copy for
      the M-row batch GEMM -- the f32 lm_head re-read 2.1GB per batch step;
      was M=1 174, M=2 136, M=4 243, M=5 290, M=8 407, M=16 602 on
      2026-10-28; all M re-verified NaN-free + fresh-cache replay bitwise).
      (re-baselined 2026-10-28 after down_proj moved to MXFP4 -- was
      M=1 135, M=2 133, M=4 224, M=5 253, M=8 332, M=16 444 on Q6K batch
      GEMV; M=1 rose again 141 -> 174 with the lm_head BK=512 fix; all M
      re-verified NaN-free + fresh-cache replay bitwise).
      M>=2 uses the generalized M-row q6k batch kernel + MXFP4 tensor-core
      Q/K/O/gate/up (m_valid-masked activation quant); M=1 routes to the
      single-seq CUDA graph path.
- MXFP4 M=64: 55.6 TFLOPS; register-blocked rb4 variant (m16n32/warp,
      large-n grids only): 141.6 TFLOPS at (128, 14336, 4096); rb4m32
      (m32n32/warp, B re-reads halved): 259.9 TFLOPS isolated /
      ~67us in-pipeline on the same shape; rb2m32 (m32n16/warp, finer
      grid for small-n/long-k): 154.1 TFLOPS at (128, 4096, 14336)

If you see `Symbol cuda_device__mma_sync__... not found`, the backend is stale.
Rebuild it from upstream and set `CUDA_OXIDE_BACKEND`.

## PTX authoring rule (2026-12-11, the prefill-ignition lesson): cross-warp
smem handoffs are bar.sync, never lock-free

The q6k kpar8-family GEMVs (kernels/src/q6k_gemv_v4_ptx.rs: kpar8, the
cp.async batch, dual-block db, kpar8_moe) reduced their 8 warp partials
through a lock-free smem exchange (predicated st.shared → membar.cta →
`red.release.cta.shared.add` counter arrive / `ld.acquire` poll → thread-0
sequential sum). All three attempted forms of that handoff had
scheduling-dependent STALE-READ incidents on this hw/ptxas lineage — the
2026-10-29 bisect (mbarrier form, then the plain-arrive form) and the
2026-12-11 "prefill ignition" (the release/acquire form: 0-4 rare
one-token corruptions per 32-session qwen4 GPU ppl run under co-resident
GPU load, deterministic on a quiet box, racecheck-flagged 1.4M hazard
pairs; scripts/q4ppl/* + docs/status 2026-12-11). The fix (all four
entries, bit-identical by construction — same partials, same thread-0 sum
order): predicated `st.shared` → `bar.sync 0` ×2 (the DEFER_BLOCKING
double-bar) → thread-0 sum — the q4k family's discipline, which
racecheck does not flag. RULE: any cross-thread visibility in
hand-written PTX goes through bar.sync (or a formally verified atomic
protocol with an incident-free record); compute-sanitizer racecheck over
a real-model run is the audit tool for this class.

## Lean 4 kernel verification (`#[verify]`, cuda-oxide preview) — the tempura recipe

Upstream cuda-oxide (>= ab2b6738 "compile-time Lean 4 kernel verification
(#1851)", hardened through b9e9c240c) can PROVE Rust-level oxide kernels at
compile time: `no_oob_idx` (bounds), `disjoint_writes` (write-slot
exclusivity), `no_data_race`/`uniform_barriers` (shared memory + barriers),
`tmem_lifecycle`. Proven `mir.assert` bounds checks are ERASED before PTX
lowering, so a verified kernel's PTX has zero trap branches. First tempura
kernel verified this way: `quantize_q8_1` in tools/oxide-gemv-q4k (2026-11-28).
SINCE 2026-12-02 (branch `lean-swap8`) the PRODUCTION 8-lane
`quantize_q8_1` IS the Lean-verified form (was `quantize_q8_1_verified8`;
the pre-swap DisjointSlice body is retired): fishtank `cargo oxide build`
proves no_oob_idx + disjoint_writes inline ("bounds elided: 6"), the
emitted PTX has ZERO trap instructions in both verified kernels (vs 2-42
in the module's unverified ones), and the runtime battery + the pp128
fingerprint (170541132943326, det=OK) are UNCHANGED — the adoption
ladder's byte-identity gate held. The 32-lane `quantize_q8_1_verified`
twin stays as the recipe document. The grammar is FAIL-CLOSED: a kernel
taking `&mut [T]` cannot compile without the `disjoint_writes` proof.
NOTE (cargo-oxide 0.4.0): `--manifest-path` is rejected (kernels/build.rs
now invokes it via current_dir) and the `.oxart` OXIDEART container must
be parsed by format (kernels/build.rs does; the old scan-to-NUL
extractors produced empty or trailing-junk PTX that failed
cuModuleLoadData rc=218).

Prerequisites (LAPTOP works for `cargo oxide lean-export`; full
`cargo oxide build` needs the CUDA toolkit — run it on fishtank):

```sh
# 1. Lean 4.33.1 via elan (once per host):
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
~/.elan/bin/elan toolchain install leanprover/lean4:v4.33.1

# 2. Build the CudaOxide Lean library (once, ~1 min; cached in .lake/):
export PATH="$HOME/.elan/bin:$PATH"
cd ~/Code/github.com/NVLabs/cuda-oxide/cuda-oxide/oxide-proofs-preview && lake build

# 3. cargo-oxide >= 0.4.0 (the stock ~/.cargo/bin one may be older — install a
#    private copy rather than disturbing the shared one):
cd ~/Code/github.com/NVLabs/cuda-oxide/cuda-oxide && \
  cargo install --path crates/cargo-oxide --root ~/my-cargo-root --force

# 4. Verify (fast loop, no GPU/toolkit needed — MIR + generated Lean only):
cd tools/oxide-gemv-q4k && PATH=~/my-cargo-root/bin:$PATH:$HOME/.elan/bin:... \
  CUDA_OXIDE_BACKEND=... RUSTC_BOOTSTRAP=1 RUSTUP_TOOLCHAIN=1.99.1 \
  cargo oxide lean-export        # FAILS CLOSED on unsupported MIR / bad contracts

# 5. The real gate (runs `lake env lean` inline, erases proven checks, emits
#    PTX; needs the CUDA toolkit — fishtank):
cd tools/oxide-gemv-q4k && cargo oxide build
#    Success prints: "[lean-verifier] Verified kernel `...`" + the proved
#    clauses + "bounds elided: N ...".
```

Authoring rules learned the hard way (each cost a debug round, 2026-11-28;
three more added 2026-12-02 by the lean-argmax round):

1. **Signature**: outputs as `&mut [T]` (NOT `DisjointSlice`) when write
   indices are derived — `DisjointSlice`'s safe accessor only accepts the
   thread's own 1D coordinate, and `&mut [T]` keeps the identical {ptr, len}
   ABI so the tempura host wrapper's raw launch is unchanged. `&mut [T]`
   REQUIRES claiming `disjoint_writes` in the contract.
2. **Helpers**: `#[inline(always)]` helpers are MIR-inlined only if SMALL
   (a few statements; `f32_to_f16_bits` at ~25 stmts is NOT — expand such
   bodies manually in the verified kernel). Helpers that call
   `#[inline(never)]` intrinsics (the shuffle butterfly) are never inlined
   — expand inline, or call the whitelisted `cuda_device` wrappers
   (`warp::shuffle_xor_f32` etc.) directly.
3. **Index math in u64**: u32 index arithmetic is verified MOD 2^32 —
   `q8_blk*32 < k` does not imply `q8_blk < len` under wraparound and the
   no_oob VC fails. Cast to u64 before the guard/index expressions.
4. **Write indices for `disjoint_writes`**: express them as exact divisions
   of the global thread index guarded by the matching mod condition
   (e.g. `gid/4` written by `lane%4==0` threads, `gid/32` by `lane==0`;
   block size must be a multiple). Arbitrary derived packing indices
   (e.g. `q8_blk*8 + lane/4` chained from a differently-shaped guard) fail
   the witness automation.
5. **requires grammar**: `slice.len()`, u32 scalars, literals, `+ - *`,
   all 6 comparisons (e.g. `out_qs.len() >= out_ds.len() * 8`). Division
   is NOT supported. NONLINEAR bounds DO work: the kpar8_db port proves
   `packed.len() >= n * k_blocks * 53` with `(row*k_blocks + blk)*53 + w`
   index math in u64 (2026-12-02).
6. **Verification is additive**: the runtime gates (bench-decode-ops,
   bench-probe-*, sanitizer-gate) must still pass with the verified PTX —
   a kernel with a passing Lean contract AND green runtime probes is
   strictly better. A/B the outputs against the old PTX when the
   guards were reformulated (tempura's probes print exact values).
7. **`lean-export` rc=0 is NOT the gate** (2026-12-02, lean-argmax round):
   the exporter emits `mir_refl_rhs` for the CFG certificates
   UNCONDITIONALLY — a kernel whose uniform_barriers check is genuinely
   FALSE still lean-exports cleanly and only fails at `lake env lean`
   (or at `cargo oxide build`'s inline verifier) with a confusing
   "declaration type mismatch ... expected checkUniformBarriersWith ...
   = true". ALWAYS run the lake step on the laptop before fishtank.
   To localize a failing check, `decide`-probe the conjuncts on a
   defs-only copy of the generated module (c3 = barrier guards are .tr,
   c8 = exposed shared reads vs sharedInitDominators; see the 2026-12-02
   status entry for the probe recipe).
8. **Warp-divergent loop exits break `uniform_barriers`** (2026-12-02):
   a `sync_threads` placed AFTER a loop whose exit condition is
   warp-dependent (`while blk_a < k_blocks` with `blk_a` starting at
   `warp_id`) fails the barrier-uniformity check — the barrier's derived
   active guard is not `.tr`. Restructure to a CTA-UNIFORM trip count
   (`n_pairs = ceil(k_blocks/16)`, every thread iterates it) with the
   per-warp work as a guarded body. Numerics-neutral if the per-warp
   block ORDER is preserved (the kpar8_db port keeps blk_a =
   warp_id + 16*pair exactly).
9. **Release/acquire polls cannot order shared memory in the model**
   (2026-12-02): the kpar8_db handoff pattern (red.release.cta counter +
   ld.acquire.cta poll, racecheck-allowlisted) is NOT expressible —
   shared accesses (PLAIN or ATOMIC — atomics do NOT exempt) whose
   write->read ordering rests on a release/acquire pair classify as
   exposed reads with no init dominator (conjunct c8 fails;
   sharedInitDominators recognizes only CTA barriers and mbarrier
   completion edges as write->read edges). The provable form is
   write -> sync_threads -> read (values/order unchanged), or an
   mbarrier arrive/wait handoff (ManagedBarrier — the recognized
   alternative, untested). Recorded boundary + the mbarrier follow-up
   in docs/status 2026-12-02e.
10. **mbarrier authoring** — see the mbarrier block below (2026-12-03).
11. **Numeral-coefficient site indices need numeral-linear requires**
   (2026-12-03b, db_batch): when write sites are UNROLLED with literal
   row coefficients (out[R*n + row], R = 0..15), omega linearizes R*n
   but a variable-coefficient requires atom (out.len >= m*n, or the
   mono shape (m-1)*n + n) can NEVER link to it — mir_mul_mono SKIPS
   numeral-operand products, so the R*n <= (m-1)*n fact is never
   injected. State the requires numeral-linear (out.len >= 16*n with
   m <= 16) and make the HOST honest for it (the engine's batch out
   pool pads to ceil16(m) rows; the wrapper falls back to the PTX
   kernel when the tail is missing). Conversely (the moe negative,
   2026-12-03b): the model's other seams — 36-node symbolic-tree
   budget per index (widenDeepVal), mono ple's hidden under ite path
   conditions, rem-of-uniform breaking the uniformity checker, and
   sreg-read havoc copies through loop joins that break the race VC's
   coordinate tying — are measured boundaries, not authoring errors;
   see docs/status 2026-12-03b (2) before porting a kernel whose
   indices multiply LOADED values or re-read sregs near writes.

Scope today: Rust-level `#[cuda_module]` kernels only. The hand-written
PTX-string kernels (q4k_gemv_v4_ptx.rs, q4k_mmq_*, q6k_*, kv_scatter_write)
and the raw-pointer oxide kernels (oxide-decode-attn's `*mut f32` +
device-side run-base indirection) are OUTSIDE the grammar — see the boundary
report in docs/status/current.md (2026-11-28, updated 2026-12-02e). Verified
tempura kernels: `quantize_q8_1` (production, lean-swap8), `greedy_argmax_u64`
(tools/oxide-argmax, 2026-12-02e — production route swapped after the
fishtank gate battery), `q6k_gemv_kpar8_db_verified` (tools/oxide-gemv-q6k,
PRODUCTION decode route since 2026-12-03 — bit-identical to the PTX db kernel
by construction, probe arm 0 gates the wiring, decode fingerprint held
EXACTLY, and it measured FASTER than the PTX kernel: 231 vs 218 tok/s on
Llama-3.1-8B Q4_K_M, 3/3 reps; TEMPURA_NO_VERIFIED_Q6K=1 bisects to the PTX),
`q6k_gemv_kpar8_db_mbar` (tools/oxide-gemv-q6k, 2026-12-03 — the
mbarrier-handoff twin: warps 1-7 keep the PTX early exit; Lean-proved
(no_data_race on PARTS passes via the mbarReady edge — the release/acquire
poll CANNOT prove this), bit-identical, 1024-launch stress-clean, 234 tok/s;
opt-in via TEMPURA_Q6K_KPAR=mbar while the sync_threads twin stays the
default — the conservative provable form),
`q6k_gemv_kpar8_db_batch_verified` (tools/oxide-gemv-q6k, 2026-12-03b —
PRODUCTION m>=2 no-graph serving batch route since the q6k-allowlist-retire
round: 16 unrolled guarded row-sum sites, straight-line LACC zeroing,
numeral-linear out.len >= 16*n contract with the engine's ceil16-padded
batch out pool; inline-verified at cargo oxide build (186 bounds elided,
no_data_race, uniform_barriers), probe bit-identical per row at every
shape x m; TEMPURA_NO_VERIFIED_Q6K=1 bisects to the PTX db_batch kernel,
and the wrapper also falls back to PTX when the out slice lacks the 16*n
tail). The Lean-verified moe twin was REMOVED after five lake-red rounds —
the recorded boundary is in docs/status 2026-12-03b (2) and rule 11.
RE-TRIED 2026-12-04 on the adopted 32ad24eed Lean (#1917 exact lossless
uniform branch keys + #1918 mir-lower fixes): FAILS with the SAME
signature (validSymFunc, no_data_race on the atomic slice, the four
omega-unprovable packed-read/clamp assert goals) — the failures were
never uniformity-key collisions; boundary current as of lib 32ad24eed
(see docs/status 2026-12-04). RE-TRIED AGAIN 2026-12-09 on the adopted
4f3dfdba4 Lean (#1946 word-wraparound stripping before product probes +
scratch-omega pruning of %-bearing equalities): FAILS IDENTICALLY —
#1946 fixed probe HANGS, and the moe goals fail fast as genuine omega
counterexamples (the 53-stride/16-coefficient packed-read atoms with
the ite-clamp mono links still never injected); boundary current as of
lib 4f3dfdba4 (see docs/status 2026-12-09c). The host's moe_verified entry probe is
gated on ptx_str.contains(ENTRY_MOE_VERIFIED) since 2026-12-04 — probing
for the absent entry made cuModuleGetFunction return CUDA_ERROR_NOT_FOUND,
which compute-sanitizer counts as a memcheck error.
`moe_route_sm120` (tools/oxide-moe-route, 2026-12-04 — the rustpure
stage-3 port): the hand-written PTX MoE router as a Rust-level
`#[cuda_module]` kernel, op-for-op the PTX's sequence with the SAME
entry name and 9-param raw-pointer ABI (the tempura host launch code is
unchanged; MoeRoutePtx::try_load prefers the oxide PTX,
TEMPURA_NO_OXIDE_MOE_ROUTE=1 bisects to the in-tree PTX). OUTPUT-
IDENTICAL: ids exact / weights <= 2e-6 vs the host oracle (crate
self-test + the tempura-side test with the oxide module confirmed
loaded), and the DeepSeek-V2-Lite 32-chunk ppl gate IDENTICAL to the
PTX-route baseline (GPU 6.1470, GPU/CPU 0.9968, 0 NaN). NOT
Lean-verified (raw-pointer params; the smem knock-out rounds are the
moe-twin boundary class). kv_scatter_write stays hand-written PTX —
assessed 2026-12-04: the single-seq write index multiplies a
device-LOADED offset (the moe-negative class) and the batch twins
dereference device-resident pointer arrays (structurally outside
mir-lower); see docs/status 2026-12-04.

**mbarrier authoring (2026-12-03, rule 10):** the #[verify] grammar's
recognized mbarrier form is RAW `cuda_device::barrier::mbarrier_*` calls
(`mbarrier_init`/`mbarrier_arrive`/`mbarrier_test_wait`) whose first argument
targets an in-body `static mut BAR: Barrier = Barrier::UNINIT` — the macro's
VerifiedSharedArrayRewriter lifts exactly those into compiler-scoped unsafe
blocks (kernels/…/cuda-macros/src/verify.rs is_verified_async_barrier_call).
The `ManagedBarrier` TYPESTATE methods (`from_static().init(n)`, `.arrive()`,
`.wait()`) are NOT recognized: manual `unsafe` blocks are forbidden in
#[verify] kernels, so the typestate API is unusable there. `mbarrier_wait`
(the blocking spin helper) is an un-inlined call the exporter rejects — write
the `while !mbarrier_test_wait(...)` spin inline. Init by one thread +
`fence_proxy_async_shared_cta()` + a DOUBLE `sync_threads` (the Blackwell
DEFER_BLOCKING lesson: mbarrier ops do not require completion, so a single
bar.sync can let an arrive-on hit an uninit mbarrier). The 2026-10-29
"mbarrier raced on this hw" record applied to the hand-rolled PTX try_wait
form; the library-managed blocking form is 1024-launch stress-clean and
bitwise-stable (2026-12-03) — see docs/status 2026-12-03.

FIXED (2026-11-17): the hand-written q4k_mma_batch / q4k_streamk_batch PTX
kernels were numerically WRONG from their introduction until 2026-11-16
(misparse the Q4K sub-block nibble/scale layout AND used an invented
mma.sync fragment mapping -- 12-31% rel error vs the per-row kpar8 GEMV
on random data; found by bench-probe-q4k-batch). Both are now FIXED and
probe-gated at <= 1e-5 max rel error (measured 2.8e-9..7.5e-8, pure f32
sum-order noise): true m16n8k32 fragment layout (tid=lane&3, gid=lane>>2;
D = the mxf4 acc_coords mapping), byte group mw>>1 with hi-select on odd
mw, raw nibble / raw 6-bit scales, and the mma kernel uses the streamk
8-warp geometry. They are NOT bit-identical to the per-row kpar8 GEMV:
dispatch them only where the batch composition is fixed per capture (the
equal-position graph paths) or uniformly across ALL m (the
TEMPURA_Q4K_BATCH_KERNEL selector routes every m through them; verified
composition-invariant + ppl-clean, but costs 47-88% at m=1 -- see the
2026-11-17 status entry; default stays kpar8). The correct bit-identical
general-M Q4K batch kernel for the no-graph path remains
`q4k_gemv_sm120_kpar8_batch` in kernels/src/q4k_gemv_v4_ptx.rs.
Do not re-enable any new batch kernel without running that probe first.
(The OLD `q4k_batch_sm120` two-phase kernel remains DISABLED: its PTX is
M=2-hardcoded and was never rewritten -- has_sm120_batch() stays false.)

NEW (2026-11-17d): two LARGE-m tensor-core batch kernels for the
TEMPURA_PREFILL_PRECISION=exact prefill route -- `q4k_mma128_batch_sm120`
(kernels/src/q4k_mma128_batch_sm120_ptx.rs; m <= 128 = 8 statically-unrolled
m16 tiles, register accumulators, weights read ONCE per launch; per-row
numerics BITWISE-equal to q4k_mma_batch_sm120 by construction -- same
fragment mapping, warp stripe, and f32 accumulation order; probe arm in
bench-probe-q4k-batch checks both) and `q6k_mma128_batch_sm120`
(kernels/src/q6k_mma128_batch_sm120_ptx.rs; same skeleton, Q6K parsing with
a 2-mma k16 split for the per-16-element scales -- each mma zeroes one B
k16 half so each D is one sub-block's exact s32 sum, scaled by its own
(d*sc) in f32; Q8_1 ACTIVATIONS = llama.cpp's Q6_K x Q8_K class, NOT the
f32-activation class of the q6k sm120 batch GEMV -- never mix them on a
path that compares against f32-act baselines). Debug lessons baked into
the q6k probe: (a) a naive rel-to-result gate against the CPU f64
reference FALSE-POSITIVES on cancellative sums (f32 rounding is ~1e-7 x
sum|terms| but can exceed 1e-5 rel-to-result) -- the gate is
|got - ref| <= 1e-5 * sum|terms| + 1e-6; (b) the reference's h/qq/l decode
must derive from the WITHIN-BLOCK element (elem & 255), not the global
element index.

NEW (2026-11-21): q4k mmq grid.z K-SPLIT (same module,
kernels/src/q4k_mmq_batch_sm120_ptx.rs) -- the grid-fill lever for the
small-n exact-prefill shapes: q/o_proj ran 128 CTAs (75% of 170 SMs) and
k_proj 32 CTAs (19%, same latency as n=4096). CTA z = ctaid.z owns
k-blocks [z*kb/S, (z+1)*kb/S); partials land in partials[z*m*n..] and the
NEW `q4k_mmq_split_reduce` entry (same module) combines them in ASCENDING
z (fixed order, deterministic). splits == 1 is the numerically-UNCHANGED
unsplit path. Numerics at S>1: per-split accumulation identical, the
combine changes only the f32 SUM ORDER (the mma128-class band) -- gated by
bench-probe-q4k-batch's SPLIT arms (S=2/S=4 at every shape x m vs
mmq_cpu_mirror_split, ulp-level). Host:
forward_mmq_split_batch_d2d_rows; engine heuristic is n-ONLY (never the
runtime m -- composition invariance): slots=(n/128)*4, S=round(640/slots)
for slots<256 else 3, clamp [1,8]; TEMPURA_Q4K_MMQ_SPLIT=0 bisects off.
MEASURED (RTX 5090, exact pp128): k_proj 0.059 -> 0.019 ms (S=8), q/o
0.060 -> 0.049 (S=5), gate/up 0.157 -> 0.146 (S=3); end-to-end exact 4381
-> 5189 tok/s. The q6k_mmq kernel had the SAME fill problem on the
[4096,14336] shape (sweep: 0.206 -> 0.158 at S=5) -- ported same day, see
the q6k k-split block below.
REGISTER LESSON: the splits param must live in a register NOT clobbered by
the thread decomposition (%r7 is warp_id -- the writeback branch read
warp_id and warps != 1 dereferenced the null partials pointer; two probe
rounds to find, first the branch polarity then the clobber).

NEW (2026-11-21b): q6k mmq grid.z K-SPLIT (kernels/src/
q6k_mmq_batch_sm120_ptx.rs + oxide_q6k_gemv_host.rs) -- the q4k split
pattern ported to the Q6K mmq kernel for the 128-CTA down_proj shape
(n=4096: (n/128)*4 = 128 CTAs on 170 SMs). Same mechanics: ctaid.z owns
k-blocks [z*kb/S, (z+1)*kb/S), partials[z*m*n..], fixed-order
q6k_mmq_split_reduce combine, splits==1 = the unchanged unsplit path.
Host: forward_mmq_split_batch_d2d_rows + has_mmq_split_batch (NOTE: the
kernel entry now takes 9 params -- the UNSPLIT host launch passes
splits=1/partials=0; an early build that passed 7 params made every mmq
launch an illegal-memory-access 700). ENGINE heuristic (n-ONLY,
composition-invariant): slots < 256 -> S = round(640/slots) clamp [1,8];
slots >= 256 stays UNSPLIT -- unlike the q4k side, the q6k large-n shape
is lm_head (n=128256, k_blocks=16) where S*128*128256*4 B of partials
traffic dominates any fill gain. TEMPURA_Q6K_MMQ_SPLIT=0 bisects off.
Probe: bench-probe-q6k-batch arm 4b (S=2/S=4 vs the split CPU mirror,
bit-identical measured, + the 2e-3*abssum class band vs mma128).
MEASURED (RTX 5090, exact pp128): end-to-end 5189 -> 5584 tok/s
(+7.6%; the down_proj split bought ~1.7 ms/step, more than the isolated
0.05 ms sweep delta suggested -- the split also relieves the q4k gate/up
CTAs' co-residency competition). llama.cpp gap 1.4x -> 1.31x.

MEASURED WASH (2026-11-21c, do not rebuild without new evidence): the two
q4k_mmq epilogue restructures -- (a) FMA-FORM (acc += d8*fma(D, ax,
ay*rs), 12 fp ops per (g,jt) vs 18; entry q4k_mmq_batch_sm120_ffma) and
(b) F16X2 packed pos products (two mul.f16x2 per (g,jt) + cvt unpacks;
entry q4k_mmq_batch_sm120_h2, needs .b32 operand regs -- mul.f16x2
REJECTS .u32 regs, ptxas "arguments mismatch") -- are BOTH a WASH at
every prefill shape (bench-probe-prefill-tc, projections-only tok/s:
scalar 8104, ffma 8079 (-0.3%), h2 8028 (-0.9%)). The paper analysis was
right: the f16 pipe does not dual-issue under the cvt wall on sm_120,
AND the kernel is not fp-issue-bound at all (cutting the fp op count 33%
moves nothing -- the binding constraint is elsewhere: staging/latency/
co-residency). Both variants stay in-tree opt-in via
TEMPURA_Q4K_MMQ_EPILOGUE=ffma|h2 (measurement-only, different numerics
class, NOT mirror-gated); default stays the scalar chain.

NEW (2026-11-20): `q6k_mmq_batch_sm120` (kernels/src/q6k_mmq_batch_sm120_ptx.rs,
PTX generated by ptx()) -- the q4k-mmq treatment ported to the Q6K exact-
prefill projections and the DEFAULT for the exact route's m>16 Q6K GEMMs
(TEMPURA_Q6K_PREFILL_KERNEL=mma128 bisects back to the exact-int kernel,
=sm120 to the f32-activation batch GEMV): one CTA covers 128 neurons x 32
tokens, single 37888-B dynamic-smem cp.async staging buffer (2 CTAs/SM;
the q4k lesson -- co-residency beats double buffering), raw ql/qh staged
with a BORROW-FREE SWAR s8 unpack at A-fragment load (per 4-element word:
((ql>>sh)&0x0F0F0F0F | (((qh>>qsh)&0x03030303)<<4)) + 0x60606060 ^
0x80808080 -- per-byte x+96 never carries and the bit-7 toggle maps it to
the two's-complement encoding of x-32 for both halves of the range; 8 ops
instead of ~28 scalar ones), f16 (d*sc) pre-extraction computed as ONE
f32 product rounded once to f16 (cvt.rn.f16.f32 -- NO pre-rounding of d,
so arbitrary f32 d matches the CPU mirror exactly; real GGUF d is
f16-exact anyway), and the 2-mma k16 split for the per-16-element scales.
Probe arm 4 in bench-probe-q6k-batch: BIT-IDENTICAL to the CPU mirror
(ulp-level gate 1e-5) + class band vs mma128 (2e-3*abssum,
cancellation-aware). MEASURED (RTX 5090, exact mode pp128): q6k stack
6.9 -> 4.64 ms/step (1.49x), end-to-end exact 4101 -> 4381 tok/s;
q4k_mmq now dominates the step at 20.3 ms (71%) -- the remaining levers
(f16x2 scale pipes on the q4k epilogue, GLU-fused writeback, k-split grid
fill for the 128-CTA down_proj shape) are recorded in the 2026-11-20
status entry. Debug lessons baked into the probe: the mirror's abssum
must keep |.| on each term (a signed accumulation collapses to ~|acc| on
cancellative sums and blows up the band gate); the probe's random d must
be f16-exact like real GGUF data (a random f32 d exposes double-rounding
differences that never occur in production).

NEW (2026-11-19): `q4k_mmq_batch_sm120` (kernels/src/
q4k_mmq_batch_sm120_ptx.rs, PTX generated by ptx()) -- the llama.cpp-mmq-
structured exact-prefill kernel and the DEFAULT for the exact route's
m>16 projections: one CTA covers 128 neurons x 32 tokens, operands staged
through ONE 29696-byte dynamic-smem buffer via cp.async (3 CTAs/SM
co-reside and cover each other's staging latency -- the double-buffered
variant measured SLOWER at 1 CTA/SM, and J=64 slower still from the grid
tail; see the 2026-11-19 status entry), weights staged as RAW nibble
words with the planes unpacked at A-fragment load, and the weight scale
products (d*sc)/(dmin*mv) computed as f16 (mul.f16) at staging --
llama.cpp mmq's numerics class. NOT bit-identical to mma128/kpar8 (the
f16 roundings): bench-probe-q4k-batch's mmq arm gates it vs the per-row
kpar8 reference at the class band (measured 3-8e-5, gate 2e-3) AND vs a
CPU mirror of the exact op sequence (ulp-level, gate 1e-5; the mirror
must use the oxide quantizer's TRUNCATING f32_to_f16_bits for d8 and RNE
for the mul.f16 scale products -- tempura's shared f32_to_f16 truncates
and cannot model mul.f16). End-to-end gates: MMLU 96.8% agreement,
ppl 8.0863. Fallback/bisect: TEMPURA_Q4K_PREFILL_KERNEL=mma128.

NEW (2026-11-18): `q4k_mma128w_batch_sm120` (kernels/src/q4k_mma128w_batch_sm120_ptx.rs,
PTX generated by `ptx()` -- OnceLock, not a const str) -- the WIDE-neuron
mma128 variant: 64 neurons/block (8 warps x 8 neurons, WARP-OWNED -- no mw
stripe, warp-private header smem synced with a CTA bar per k-block
(bar.warp.sync was tried first but racecheck cannot model warp-scope
barriers and flags the header handoff as hazards -- the CTA bar is
racecheck-visible and measured cost-neutral),
direct-store epilogue, no cross-warp reduction; grid.y splits the row range
via the row_span param so small-N shapes fill the SMs). Numerics: same
per-element fp op sequence as mma128 but SEQUENTIAL (kb, mw) accumulation --
NOT bitwise vs mma16/mma128; probe-gated <= 1e-5 vs kpar8 (measured
1e-8..4e-7; probe arm `mma128w`, runs when n % 64 == 0). MEASURED VERDICT
(2026-11-18): a WASH vs mma128 at every prefill shape (best grid_y swept
1/2/4/8; host heuristic targets ~256 blocks) -- the wide layout removes the
activation L2 re-reading (8x) and the per-kb CTA bars, and neither was the
bottleneck; the kernel is bound by the per-mma f32 scale chain + A-fragment
global loads, which are layout-independent. Opt-in via
TEMPURA_Q4K_PREFILL_KERNEL=wide; default stays mma128. Also 2026-11-18:
quantize_q8_1 (tools/oxide-gemv-q4k/src/main.rs, the oxide PTX) now stashes
the block's exact integer
q8 rowsum in the HIGH 16 bits of the ds word (llama.cpp's Q8_1 ds layout);
all other consumers read only the low f16 via b16 loads and are unaffected;
q4k_mma128 reads it for the min term (bit-identical numerics, ~40 fewer
ops/tile; the 2026-11-17d follow-up (a)).

WARNING (2026-11-16, Q6K): the two-phase `q6k_gemv_sm120_batch` (the
equal-position graph-path kernel) is NOT bit-identical to the per-row
kpar8/kpar8_db GEMVs (max rel err 6e-5..2.4e-4 on random data -- its
cross-warp reduction is a 3-step lane butterfly, not the per-row
kernels' sequential thread-0 sum; see bench-probe-q6k-batch, which
prints the comparison). It stays on the graph paths where the captured
composition is fixed; NEVER route a ragged/no-graph path through it.
The correct general-M Q6K batch kernel for the no-graph path is
`q6k_gemv_sm120_kpar8_db_batch` in kernels/src/q6k_gemv_v4_ptx.rs (the
kpar8_db warp structure with an m-loop; bit-identical per row to the
per-row db GEMV, probe-gated).

FIXED (2026-11-17): `q4k_gemv_sm120_dp4a_kpar8_dual_block` (kernels/src/
q4k_gemv_v4_ptx.rs) read past the Q8_1 activation scratch on ragged
k-block tails (e.g. down_proj kb=56) since its introduction: the B-side
clamp selected A's FULL q8_blk_lo (already containing the mw*2 offset)
and added mw*2 again, indexing blkA*8+mw*4 -- up to 6 slots past
act_ds/act_qs at the last block. The loaded values were discarded by
the predicated accumulate (all numerics gates passed while the reads
were live); under compute-sanitizer the read faulted (error 719). The
q6k db kernels are immune (they branch-skip block B instead of
clamping). REGRESSION GATE: `bash scripts/sanitizer-gate.sh` (this
host, repo root) -- memcheck over both probes + bench-decode-ops,
racecheck/initcheck on the probes. Its one allowlist: racecheck's
hazards on the q6k kpar8_db/db_batch release/acquire smem handoff
(red.release.cta counter + ld.acquire.cta poll -- racecheck cannot
model scoped-atomics ordering; the pattern is the 2026-10-29 FIX for
the real cross-warp race and is determinism-gated). If you edit those
kernels, re-audit the hazard offsets against the new SASS rather than
extending the list. Any new PTX kernel or oxide host scratch-reuse
path should land with this gate green -- and check scratch reuse sites
against the ACTUAL n/k of every caller, not just the engine's
(oxide_q4k_gemv_host.rs now enforces out-scratch >= n at every reuse).
SAME CLASS, the x side (2026-12-31, #50 rung 6): every kpar8 kernel
reads ALL k_blocks*256 activation elements regardless of n -- the
oxide_q6k_gemv_host m=1 seam (launch_kpar_on / launch / launch_on /
forward_db_forced_d2d) now enforces the Lean twin's contract
(out >= n, x >= k_blocks*256, packed >= n*kb*53) FAIL-CLOSED; the
nemo_gpu_probe kb=24-vs-x=3072 invocation was the rung-6 OOB (fixed
4fcdc8b5). Size probe/prod x at kb*256, never k/128.

FRESH-WORKTREE PTX TRAP (2026-12-10f, q4ppl round — cost one discarded
ppl build): `tools/oxide-gemv-q4k/oxide_gemv_q4k.ptx` is UNTRACKED
(regenerable, cargo oxide build). In a fresh checkout with no
cargo-oxide in PATH, kernels/build.rs's `ensure_ptx_file` writes an
EMPTY `OUT_DIR/oxide_q4k_gemv.ptx`, `include_bytes!` bakes the empty
embed into tempura-kernels, and — the load-bearing part —
`OxideQ4kGemv::try_load` (kernels/src/oxide_q4k_gemv_host.rs,
~line 250) returns None at the empty-embed gate BEFORE ever attempting
the HAND-WRITTEN sm120 modules (q4k_gemv_v4_ptx etc.), so ALL q4k GPU
kernels vanish silently: the qwen4 upload drops to `q4k=12288 /
38.68 GB` (the healthy line is `q4k=12336 / 50.06 GB`), the m>1
prefill falls to per-GEMM cuTile-JIT tile kernels, and the run is ~40x
slower IN A DIFFERENT NUMERICS CLASS with zero warnings. The out-dir
file is STICKY once written empty (ensure_ptx_file returns early while
it exists; include_bytes! content changes never trigger recompiles) —
copying the crate-root PTX after the first build does NOT fix it. Fix
protocol: copy the crate-root PTX (from a host that ran `cargo oxide
build`, byte-identical across hosts), `rm -f target/release/build/
tempura-kernels-*/out/oxide_*.ptx` + remove the kernels fingerprints
(`rm -rf target/release/build/tempura-kernels-*
target/release/.fingerprint/tempura-kernels-*`), rebuild, then VERIFY
the runtime log shows `oxide-gemv-q4k: loaded sm_120 v4 PTX` (the q6k
module has an independent file path and survives the empty embed; q4k
does not). Any arm-gate script should assert that line before
accepting a record (see scripts/q4ppl/ladder.sh). The structural fix —
attempting the hand-written sm120 modules even when the oxide core
embed is empty — is the recorded q4ppl follow-up.

STALE-EMBED FINGERPRINT + GEOMETRY PROBE (2026-12-28, the #23 GB10
window bisect — read together with the FRESH-WORKTREE PTX TRAP above):
a FULL-SIZE stale `oxide_gemv_q4k.ptx` (the pre-2026-11-28 32-lane
quantize_q8_1, md5 f4ad2283..., shipped as the mma16 round's crate-root
fallback) is invisible to the stub guard AND to every numerics gate that
quantizes through the blocks/4 sites — those match the stale geometry;
only the blocks/16 window site corrupts, silently (4x under-launch ->
zero activation rows -> the m>16 whole-window false alarm that cost a
bisect round). Since the embed-verify round the artifact class carries a
FINGERPRINT and fails LOUD at build AND load:

- `kernels/src/oxide_ptx_fingerprint.rs` (one source, compiled into both
  build.rs and the crate): the md5 registry + the
  `quantize_q8_1_verified`-entry discriminator (the post-2026-11-28
  module marker). A stale md5 or a missing entry PANICS the build —
  every non-empty OUT_DIR embed is verified at the end of build.rs
  (extraction, the crate-root fallback copy, AND out-of-band swaps: the
  embed file is rerun-if-changed, so a swap can never silently re-bake)
  — and try_load panics on the same check. EMPTY stays the documented
  non-fatal fallback (try_load None, cuTile takes over). The runtime
  load line prints the md5 provenance; an UNREGISTERED md5 on a fresh
  legitimate rebuild is fine (structural + probe passed) — the
  build-side line needs `cargo build -vv` (this cargo hides build-script
  stderr on success).
- try_load ALSO runs the <1 s GEOMETRY PROBE (`quantize_geometry_probe`):
  the module's own quantize_q8_1 must fully cover the production window
  grid on x=1.0 over fresh zeroed scratch — any zero qs/ds word is
  under-coverage (the stale signature), so ANY geometry drift fails
  closed even if it passes the structural check.
  `TEMPURA_NO_Q8_EMBED_PROBE=1` skips it with a loud marker (the A/B
  bisect arm).
- The stale artifact is committed as
  `kernels/tests/fixtures/oxide_gemv_q4k_stale_f4ad2283.ptx` — the
  negative control for the fingerprint unit tests and the GPU probe
  test (which loads it through the same cuModuleLoadData path and
  asserts the rejection).
- EVERY `quantize_q8_1` launch site uses `Q8_BLOCKS_PER_CTA` (= 16) as
  its grid divisor (oxide_q4k_gemv_host.rs) — never add a quantize
  launch with a different divisor; the two-era coexistence (blocks/4
  relics + the blocks/16 window site) is what turned the stale embed
  into a silent false alarm. The q6k host quantizes through the q4k
  host's window fn (no sites of its own).
- After a `cargo oxide build` kernel-source change, appending the new
  (md5, provenance) to PRODUCTION_Q4K_PTX_MD5 is optional for the gates
  (structural + probe decide) but is the bisect-grade identity: arm
  scripts grep the load line, and a recorded md5 annotates it.
