# tempura

Rust-native LLM inference server, started as a translation of llama.cpp and
now an independent engine. **Research project today; the ambition is a real
competitor to llama.cpp (local/CPU/edge) and vllm (served/GPU).** The
differentiator is verification-first architecture: every layer — from
quantization bit-packing to the batch scheduler — carries machine-checked
proofs (Kani, Verus, TLA+) alongside the production code.

**STANDING CONSTRAINT (EP phase, from the user, 2026-12-10): DEEPSEEK IS
BANNED — no DeepSeek models (V2-Lite or otherwise) in any gate, test,
bench, or example of the expert-parallelism phase. Qwen4-35B-A3B is the EP
flagship; the qwen4 MoE config class (softmax-topk, sigmoid-gated shared
expert) is the target semantics. The MLA/DeepSeek code paths stand but are
out of EP scope. SCOPE CLARIFICATION (owner, 2026-12-23): the regulatory
ban covers COMPILATION and EP-GATE work; DeepSeek-MLA INFERENCE validation
(the mla-gpu rounds onward) is exempt and its ppl gates keep running —
recorded on issue #17.**


**STATUS lives in `docs/status/current.md` (the `status` reference) — read it
before planning work. It lists verified gaps and open items; do not assume they
are done. Record session progress there, not in this file; archive completed
items to `docs/history/`.**

Hardware-agnostic core, Rust-native acceleration:

  - CPU SIMD for Intel, AMD and ARM processors (x86 AVX2/AVX-512/F16C/VNNI
    optimized today; ARM NEON/SVE pending),
  - NPU via zeolite (engine feature `npu-intel`, #26: the compiled-blob
    ppl arm; kernel-api's NPU graph traits + the kernels `npu-intel`
    stub are DELETED (2027-01-01, owner ruling on org#10 R8/V4: zero
    consumers, todo!()-only, the blob's argument table IS the graph
    interface — restore with the first consumer, the prefill-chunk blob
    form #52 names; `npu-qualcomm` went first, 2026-12-29),
  - NVIDIA via cuda-oxide (the org fork: git dep `smgglrs-ai/cuda-oxide`
    @ tag `v2026.12-capture`, upstream `NVLabs/cuda-oxide` + the
    capture-tolerance patches — org #10 R2).

**GB10 CLUSTER (TP phase substrate, 2026-12-08):** three DGX Spark-class
nodes — gx10-9b99.local (192.168.1.91), gx10-a772.local (192.168.1.92),
gx10-d33b.local (192.168.1.93); aarch64 Grace-Blackwell (sm_121), 20 cores,
122 GB UNIFIED memory (device memory IS host memory — no cuda_copy needed in
UCX for device-adjacent transfers), driver 620.70.10, CUDA 13.5 (nvcc at
/usr/local/cuda-13.5/bin, OFF PATH), RHEL 10.3, rustc 1.100.1 + the pinned
nightly-2027-01-01 aarch64. **BIG.LITTLE TOPOLOGY (verified on all three,
2026-12-11): Cortex-X925 PERFORMANCE cores = CPUs 5-9 and 15-19 (3.9 GHz);
Cortex-A725 efficiency = CPUs 0-4 and 10-14 (2.808 GHz)** — the O/S
scheduler splits threads freely over BOTH, so any unpinned parallel run
lands half its threads on the efficiency cores. tempura's pools do NO
affinity pinning (TEMPURA_POOL_THREADS is a worker COUNT, not a core set)
— pin the perf set via `taskset -c 5-9,15-19` for GB10 benchmarks/gates
(the r30+ scripts do; affinity is scheduling, not arithmetic); pool-side
perf-core selection is the recorded follow-up. All GB10 CPU-side perf
numbers recorded before 2026-12-11 (rounds 27-29 prefill etc) were
default-affinity — re-measure pinned before comparing.
  **GB10 GPU (round 32, 2026-12-22, branch tp-gpu):** the sm_121
  Blackwells run the ENTIRE kernel stack through PTX JIT — the
  hand-written sm_120a PTX modules (mma/mmq/kpar8/glu/moe classes;
  probe-q4k/q6k-batch PASS in full at the recorded gates), the cuTile
  JIT (bench-kernels green; the ~/.cache/cutile/kernels cache gets
  sm_121 entries on first run), and the oxide GEMV PTX (target-arch
  neutral — q2/q4k build natively on aarch64; q6k/argmax/moe-route
  HIT AN ARCH-DEPENDENT cuda-oxide mir-importer BUG ("launch-bounds
  marker has 0 generic arguments; expected exactly 2" — the identical
  tree builds green on fishtank x86; the launch_bounds spelling is
  the trigger, ROUTED to the cuda-oxide owner; the WORKAROUND is
  building those on x86 and dropping the .ptx at the crate roots —
  kernels build.rs picks it up). NO nvidia-peermem on the GB10s means
  cuMemAlloc/cuMemHostRegister'd memory is NOT RDMA-registrable
  (reg_mr EFAULT). THE UNIFIED-MEMORY COMPOSITE (the round-32
  architecture decision, measured on 9b99-a772): plain host malloc ->
  ibv reg_mr -> THEN cuMemHostRegister(DEVICEMAP) — the SAME pages
  serve the NIC (9.1 GB/s cross-node RDMA), the SMs (coherent both
  directions, cuStreamSynchronize is the fence), and the CPU (31
  GB/s). ORDER MATTERS: registering with CUDA FIRST breaks reg_mr
  (EFAULT); flags=0 (no DEVICEMAP) gives no SM access; DEVICEMAP
  costs no bandwidth. cuMemAllocManaged is rc=201-unsupported on
  GB10. GPU-resident wire buffers for TP/EP = composite host memory
  (crates/tp-ring/src/bin/tp_uv_gpu.rs is the probe;
  TEMPURA_HR_FLAGS selects the register flags).
  **GB10 GPU COMPOSED (round 33, 2026-12-22, branch tp-gpu2):** the
  composite is IN THE WIRE — `crates/tp-ring/src/composite.rs`
  (dlopen'd libcuda, zero deps, degrades to CPU-only without a
  driver; RETAINS the primary context — ONE context per process,
  shared with cuda-core; and binds the _v2 driver symbols FIRST:
  the unversioned legacy entry points return rc=201 INVALID_CONTEXT
  under a retained primary on this driver stack — the round-33
  "context contradiction" was this ABI split, root-caused by
  `tp-uv-ctx` on 9b99, not a driver wall) +
  `TEMPURA_WIRE_COMPOSITE=1` in the UvWire bind (the ring data/stage
  + a2a stage/send pairs become page-aligned reg_mr->
  cuMemHostRegister(DEVICEMAP) allocations; `composite_ptrs()` gives
  the kernel-facing dev VAs; a composite-enabled bind with NO live
  dev ptrs is a GATE FAILURE, never a fallback — ep_gate panics +
  COMPOSITE_ENGAGED per rank, the fabric3 gate asserts it). Wire-level coherence gate:
  `tp-uv-coh` / scripts/tp-gpu2/run-wire-coh.sh (ALLOC/SM-CPU/COH-R/
  COH-F legs; loopback + fabric PASS). THE COMPOSED GPU ENGINE
  (stage-1 class): `forward_qwen4_ep_tp_on_gpu` (qwen4.rs) +
  ep_gate `--gpu` — per-rank shards in DEVICE memory, bridge GEMMs,
  BIT-EXACT vs mono-GPU under the class-pinning bisects (see
  forward_qwen4_ep_tp_on_gpu's doc; NO_Q4_RES/NO_Q4_QSA_PREFILL/
  NO_Q4_MOE_PF_FULL_PREFILL/NO_Q4_MOE_GROUPED both arms) — gated at
  TOK=4/16 across the three GB10s (scripts/tp-gpu2/run-fabric3-gpu.sh,
  fingerprints == mono-GPU, greedy parity; composed 2.2x prefill /
  1.7x decode vs mono-GPU, 0.385x VmHWM). THREE from_quantized
  shard-geometry rules (lm_head + BOTH o_proj upload sites derive
  dims from the TENSOR, never the config — a composed shard's
  replicated o_proj is full-width while the local config q_dim is
  windowed). The x86 laptop cannot compile-check cutile-gated code
  (no toolkit) — fishtank compile-check before every GB10 build; GB10
  cargo builds went STALE silently twice (touch + rm-first, verify a
  marker string in the binary). The composed m=1 res-stack decode,
  and the per-rank grouped MoE blobs are the
  recorded follow-ups.
  **m>16 BRIDGE FIX (round 34, 2026-12-23, branch tp-m16):** round
  33's "TOK=64 blocked by the m>16 bridge pathology (kernels-side)"
  was a MISATTRIBUTION, closed by three fixes: (1) the gate build
  (`ep_gate --features uverbs,cutile`) carries NO oxide-gemv, so Q4K
  m>1 GEMMs silently fell to the per-call host-dequant tail (~40
  ms/call; 18k+ calls at m=64 = the wedge; Q6K unaffected — its
  batch kernels are cutile PTX); fixed by the per-weight F32 DEQUANT
  CACHE (engine cutile_gpu_forward.rs; LRU, TEMPURA_F32_DEQUANT_
  CACHE_MAX_MB default 12288, TEMPURA_NO_F32_DEQUANT_CACHE bisects;
  bit-identical to the per-call class — enabling the oxide batch
  kernels would flip the Q4K upload format and stays the recorded
  kernels-side follow-up), (2) the eviction RETIRE LIST (16 entries/
  2 GiB, stream-sync drain before Arc release — the immediate drop
  was a UAF: cuda-core frees are not stream-ordered vs in-flight
  GEMMs, the clean-run TOK>=32 context-poison/spin class;
  TEMPURA_NO_DEQUANT_RETIRE bisects), and (3) MADV_POPULATE_READ on
  the model mmap (engine gguf_loader.rs): GB10 file-backed minor
  faults cost ~458 us each under heavy CUDA engagement (8.5M pages
  = ~65 min; the bulk prefault maps all PTEs in ~0.07 s; no-op on
  ordinary hosts). TOK=32 (fp d3fa6faaa390abfb) and TOK=64 (fp
  bb50f90d0aa46cdf) now complete on a772; TOK=4/16 held on all
  three nodes. THE REMAINING OPEN ITEM: a kernel/shape-specific GEMM
  STALL at m>=32 (GPU hw verified healthy on the wedging node;
  a772 27-75 s, 9b99/d33b indefinite) — routed to the kernels owner
  (TEMPURA_Q4_GEMM_TRACE=1 is the per-call trace for the hunt).
  **GB10 GPU ZERO-COPY A2A (round 34, 2026-12-22, branch tp-zcp): the
  round-33 "zero-copy a2a send" follow-up CLOSED at the WIRE level.
  The a2a dispatch/combine/gather send paths no longer materialize
  frames: `A2aWire::post_direct` (alltoall.rs) hands the driver a
  `FrameWriter` over the wire's OWN send slots — one slot exposed at a
  time, gated before exposure (the peer's consumed-count: writing a
  slot before its previous occupant is reported consumed races the
  NIC), posted as it fills; `fill_frame` writes the frame layout
  straight into the composite pages, and `RowsSource::Gather` writes
  the engine's dispatched rows DIRECTLY from the activation slice (the
  copy chain's FOUR payload crossings — ep.rs's per-peer gather Vec,
  the frame Vec, the per-seg chunk Vec, the slot memcpy — collapse to
  ONE gather write into NIC-readable memory). UvWire: `a2a_post_slot`
  posts slots AS WRITTEN (the no-copy core; a2a_post_seg = copy +
  post_slot, the fallback), `a2a_reserve_send`/`a2a_reserved_segs`/
  `a2a_post_reserved` = the UPFRONT kernel-writer surface (a small
  frame's payload slots gated upfront, host VA + composite dev VA —
  an SM kernel can be the writer, cuStreamSynchronize before post),
  `TEMPURA_NO_ZCP_A2A=1` bisects to the copy arm, `a2a_zcp_stats()` =
  the copy inventory (ep_gate prints A2A_ZCP lines; the fabric3 gate
  surfaces them, ZCPOFF=1 = the A/B arm). WIRE PROTOCOL UNCHANGED —
  same segmentation, 24-B header, tags; only WHERE the bytes come
  from. The tp-uv-coh ZCP-A2A leg: the SM writes an a2a frame's
  payload into the send slot's dev VA, the peer parses those pages
  bit-exact (loopback + fabric gates assert it). The combine-chain
  frame carries ZERO ids — flen is FRAME_HEAD + payload, NOT
  frame_len(m,..) (the 52-vs-56 unit-gate find). The receive-side
  fold (frame_parse's Vec assembly + the stage-to-pending copy), the
  ring's own buffers, and the res-stack decode's zero-copy are the
  recorded follow-ups.**
  d33b WAS off-limits through rounds 21-26
(a foreign vLLM engine); CLEARED + BROUGHT UP 2026-12-09 (TP round 27:
no-root nixl152 + ucx123ib prefixes scp'd from 9b99 — built prefixes
are arch-portable; check for foreign processes before loading it, and
note the whole fleet went through a rolling-reboot cycle that day);
re-probed IDLE twice since (2026-12-23 org-level probe; 2026-12-24
16:37 CET: load 0.09, 88 GB free, disk 54%, no vLLM) — the NEON kernel
round (#7) built + gated on it.
**aarch64 BUILDS GREEN since the port merge 33875ca (2026-12-08d)** —
workspace 0 errors, kernels 536/0 on gx10-a772 dotprod hardware; the
residual aarch64 debt is PERF + PROOF (the NEON vec_dot set is COMPLETE:
all 12 arch/arm/quants.c kernels via the #7 round 2026-12-24 —
q4_K/q6_K/q8_0/q4_0 + q5_K/q3_K/q2_K/q4_1/q5_0/q5_1/q2_0/q1_0, the
quants_llama.rs alias surface — PLUS the #47 round 2026-12-26: the 9
vec_dot.rs REGISTRY formats (iq4_nl/iq4_xs/iq2_xxs/iq2_xs/iq2_s/
iq3_xxs/iq3_s/iq1_s/iq1_m in vec_dot_neon_iq.rs + the shard-b
tq2_0/tq1_0/mxfp4/nvfp4 in vec_dot_neon_tq.rs), runtime dotprod
detection + scalar fallback, gated on gx10-d33b with strict C-vector
crossval arms vs the ggml-generic oracle; TEMPURA_NO_NEON_IQ bisects;
SVE/SVE2 variants remain the open porting item — the GB10s are
SVE-capable), nightly-bound f16
stdarch, f16 KV disabled) — the open item the ggml-displace line owns
(see docs/status 2026-12-09b/c). Fabric: every
node pair is directly connected by TWO 200 Gb/s mlx5 ports (full triangle);
9b99↔a772 rides 10.12.0.0/31 (enp1s0f0np0↔enp1s0f1np1) and 10.12.2.0/31
(enP2p1s0f0np0↔enP2p1s0f1np1); 9b99↔d33b 10.13.0.0/31 + 10.13.2.0/31;
a772↔d33b 10.23.0.0/31 + 10.23.2.0/31; measured TCP ~97-99 Gb/s
(4-stream iperf3), single-stream ~45 Gb/s. NIXL 1.5.2 + UCX 1.23.0 at
~/.local/{nixl152,ucx123} (DRAM stack) and the VERBS UCX build at
~/.local/ucx123ib on ALL THREE nodes (UCX 1.23.0 --with-verbs
--enable-mt --without-cuda, no-root; nixl loads it via LD_LIBRARY_PATH
ordering, same ABI). RDMA devices mlx5_0..3 map PCI-verified
SYMMETRICALLY on all three nodes (mlx5_0=enp1s0f0np0, mlx5_1=enp1s0f1np1,
mlx5_2=enP2p1s0f0np0, mlx5_3=enP2p1s0f1np1); raw single-put ceiling
~11.6-11.7 GB/s per pair (putbw, all three pairs measured 2026-12-09).
DEVICE PINNING (round 27): NEVER a multi-device UCX_NET_DEVICES list —
UCX multi-device ep resolution does NOT pick the reachable device on
the p2p triangle (verified with raw ucx_perftest, both list orders,
unpinned), and nixl 1.5.2's `device_list` backend param is a NO-OP (the
mdsize diagnostic: pinned and unpinned mds are byte-identical). The
working mechanism is tp-ring's PER-PEER AGENTS: TEMPURA_RING_SUCC_DEV /
TEMPURA_RING_PRED_DEV name the mlx5 facing each peer; NixlWire creates
one NIXL agent per link, setenv'ing UCX_NET_DEVICES=<dev>:1 immediately
before each backend creation (each Agent's ucp_init re-reads the env).
For the ring order 9b99→a772→d33b every rank's succ rides its mlx5_0
and pred its mlx5_1 (the symmetric map makes the pin list identical on
all nodes). The GB10s have NO github ssh access — sync via git bundles
(scripts/tp-ring/sync-tp3.sh) over ssh; gates: scripts/tp-ring/
run-gb10-pipeline.sh + run-fabric3.sh (the three-node gate). RING
  ALLREDUCE (2026-12-08, TP round 22, branch tp-ring): the crate
  `crates/tp-ring` — chunked ring reduce-scatter + allgather over NIXL
  Writes (send_chunk(r,t) = (r-t) mod N over 2N-2 steps; stage slots +
  reverse-write ack word; order-faithful reference = the spec), gated
  BIT-EXACT on the real fabric (N=2 cross-node ×3, N=3 with two ranks
  on one node; scripts/tp-ring/run-gb10-pipeline.sh on 9b99, drives
  a772 over ssh; loopback N=2..4 + unit gates need no NIXL install).
  ROUND 24 (2026-12-08, branch tp-batch): the per-segment notification
  chain is gone — the driver COALESCES runs of consecutive segments
  into ONE merged NIXL Write with ONE range notification ("R#lo-hi",
  airtight: the single write's completion places all the run's bytes)
  and ONE ack per spin (TEMPURA_RING_NO_BATCH=1 restores the v1
  per-segment protocol for A/B; TEMPURA_RING_BATCH_SEGS caps run
  length); the bench's splitmag fill bug (peer fill leaked into every
  timed collective) was found via the TP_RING_PROF tag timeline and
  fixed; a putbw subcommand measures the raw transport ceiling.
  Measured: 512 KiB collective a772-loopback 2971 → 237-674 µs
  (4.4-12x); cross-node decode collective 317 → 47 µs (6.8x, verbs);
  cross-node large shapes 0.19-0.25 → ~1.2 GB/s (still 8-9x under the
  11.6 GB/s verbs single-put — the residual is the dependency-gated
  lockstep + nixl's per-post ep-flush machinery; the bidi putbw
  discriminator + the GB10 fabric/engine re-measures are queued — the
  GB10s were occupied by a foreign vLLM fleet at round close). ENGINE
  WIRING (2026-12-08, TP round 23, branch tp-wire): `RingAllReduce<S:
  RingWire>`
  (kernels/src/allreduce.rs) implements kernel-api's AllReduce —
  copy-in/collective/copy-out behind a Mutex, per-call elems re-chunk
  under a max-shape wire, tier Tested; engine/src/tp.rs runs the
  Megatron-pattern LLAMA-CLASS sharded forward (column-parallel q/k/v/
  gate/up, row-parallel o/down, one ring allreduce per sublayer at the
  residual add, per-rank kv-sharded caches, sharded loader over any
  WeightLoader), gated BIT-EXACT vs the order-faithful reference
  (forward_tp_reference: same per-rank calls, ring_reference combine)
  on Qwen3-0.6B over real NIXL/UCX — two processes on a772,
  scripts/tp-wire/run.sh (TP-WIRE-PIPELINE PASS); TP=2 measured 1.30x
  mono prefill / 2.0x decode on one node. ROUND 25 (2026-12-09, branch
  tp-gen): VOCAB-PARALLEL lm_head + embedding (each rank holds only its
  vocab row range; re-assembled per forward by the new ring ALLGATHER —
  a COPY-GATHER, bit-exact by construction: the f32 arm reproduces the
  round-24 fingerprint exactly); greedy decode reduces to the ARGMAX
  COLLECTIVE (per-rank (max,idx) + a 2*world-elem gather). The ring
  allgather routes every segment through the STAGE SLOTS with a
  copy-fold — the naive direct-data write raced a fast rank's tiny
  gather against a slow peer's unconsumed larger collective (the
  allreduce's invariant: never write the peer's data unless the peer
  joined the same collective; found via concurrent-test flakiness,
  driver-level gates pin the shape). FAMILY GENERALIZATION:
  ShardedQuantWeights (ggml-typed shards sliced at BLOCK granularity,
  quantized per rank — ProjWeight/TpWeights make the forward generic
  over f32/quant) and GEMMA-3 (offset norms, embedding scale, SWA,
  GeGLU, MQA KV REPLICATION for n_kv==1 < world). REAL-MODEL GATES
  (fishtank loopback NIXL, scripts/tp-gen/run.sh, all BIT-EXACT):
  Qwen3-0.6B-Q8_0 f32 (fp 5fbf433ef1a48679, round-24-preserved) +
  quantized (fp 3c82927a23eb6af3, per-rank weight store 0.500x of mono
  — the memory-split evidence) + gemma-3-1b (fp 308bad249af466d1).
  v1 scope now: llama-class (f32 + ggml-quantized) + gemma-3 f32
  (validate_llama_class_tp asserts the boundaries; quantized gemma
  blocked by QK_K block alignment); server wiring + TP=3 real-model +
  MoE/qwen4 sharding are the recorded follow-ups. The raw-UCX bypass
  is DEFERRED BY DECISION (2026-12-09): keep UCX and NIXL.
  ROUND 26 (2026-12-09, branch tp-serve): MULTI-RANK SERVING —
  `tempura serve --tp-world N --tp-rank R --tp-coord H:P --tp-ctrl
  H:P` (feature nixl, GGUF, --device cpu). Rank 0 binds BOTH TCP
  sidecars (ring bootstrap — the p24 MdExchange pattern via tp-ring's
  coordinator_on — and the request-fanout control hub), serves HTTP
  (tokenizer/queueing stay on rank 0; the generic model is an unloaded
  stub, generation intercepts in api.rs before has_weights); workers
  connect, HELLO, and execute broadcast FORWARD/DROP frames against
  their own shard-local sessions (greedy = the argmax collective;
  sampled/penalized = the logits allgather + rank-0 sampler with the
  mono emit/penalty semantics). ONE dedicated rank-0 engine thread =
  the collective issue order (single-session-per-step v1: the batch
  scheduler, prefix caching, spec decode, logprobs/tools stay
  monolithic-only; session cap TEMPURA_TP_MAX_SESSIONS=8 with clean
  503s; SSE prefix-delta streaming per the PD discipline). GATE
  scripts/tp-server-equivalence.sh — REDESIGNED #51 (2027-01-01): the
  text-identity arms are TP-vs-TP (like-for-like association: the
  solo-TP per-request reference vs concurrent/streaming/stop/chat
  arms + a determinism arm — same prompt twice, byte-identical); the
  CROSS-ENGINE claim is the tp_gate --tf TEACHER-FORCED anchor (nll
  band + per-position argmax agreement + the near-tie decomposition
  of every divergence vs mono — TP-vs-mono free-running greedy text
  is NEVER asserted: the association near-tie class diverges by
  design, one argmax flip free-runs into a different continuation,
  org AGENTS practice 4; TP-vs-mono divergences are recorded
  informationally, 1-of-8 standing prompts at the redesign). The
  serving flush carries TEMPURA_TP_FLUSH_GRACE_MS (default 200, =0
  the round-26 bisect): the #51 RING_AG_STALL — the ms=0 flush
  returns the instant a write is in flight, the worker blocks on its
  control socket, and the just-posted argmax segment's notification
  AM is orphaned in the sender's queue — the grace waits out exactly
  that window. Two processes, loopback NIXL, on Qwen3-0.6B-Q8_0:
  greedy completions x8 prompts, 3-concurrent, completions streaming,
  stop-sequence truncation, chat non-stream + chat stream-vs-stream,
  chat-stop; the sampled arm is smoke-only (the sum-order class at
  the draw, recorded). The
  mono arm pins the TP v1 f32-KV storage class via TEMPURA_CPU_KV_F32
  (TP v1 rejects use_f16_kv at the engine gate). TWO TRANSPORT BUGS
  FOUND+FIXED BY THE GATE (both in tp-ring/nixl.rs): (1) the
  serving-shape deadlock — a forward returns with in-flight writes
  whose notification AMs only THIS side's UCX worker flushes, and a
  worker blocking on its control socket never progresses them
  (flush_grace now drains to a clean pass, data+ack writes, and both
  serving sides flush after every forward); (2) the v1 flush_grace
  DISCARDED drained notifications — a tag arriving while the peer sat
  in its post-forward flush was lost and its next collective hung
  (drain_notifs_into_arrivals now feeds the persistent arrivals queue,
  shared with poll_arrival). PERF (fishtank x86, Qwen3-0.6B Q8_0):
  TP=2 DECODE 13.2-15.3 vs mono 12.4-12.7 tok/s (TP WINS ~1.1x);
  prefill pp512 TP=2 1098-1211 vs mono 3243-3310 tok/s — loopback
  ring-bound (TEMPURA_TP_PREFILL_CHUNK=256 is the sweep optimum; the
  cross-node fabric re-measure is queued with the GB10 items). The
  serving fixes that paid: par_attention_prefill (the bit-identical
  parallel twin of naive_attention — the round-24 fingerprint
  5fbf433ef1a48679 preserved EXACTLY on the real model; the sharded
  forward's single-threaded reference attention was a 9.2s/512-token
  wall) and TEMPURA_POOL_THREADS (each rank pins cores/world workers
  before the OnceLock pool initializes — two full-size spin pools
  contended so badly that TP=2 prefill ran 8x under mono).
  ROUND 27 (2026-12-09, branch tp3): TP=3, THE THREE-NODE DEMONSTRATION
  — d33b brought up (verbs stacks scp'd), the ring at N=3 with ONE RANK
  PER GB10 over the verbs fabric (TP-RING-FABRIC3 gate ×3 bit-exact,
  checksum d20a63f0dcb8bb23), the sharded engine at world 3 BIT-EXACT
  vs the order-faithful reference (TP-WIRE3-PIPELINE PASS on
  SmolLM2-135M — 9 q/3 kv heads split 3/1 per rank; per-rank weights
  113,239,296 B vs mono 339,436,800 B = the 0.3335x memory split), and
  the serving demo across all three nodes (TP-SERVE3 PASS — rank 0 HTTP
  on 9b99, workers on a772+d33b, greedy determinism the hard arm).
  LOAD-BEARING TRANSPORT FINDING: UCX multi-device NET_DEVICES lists do
  NOT resolve per-ep on the p2p triangle (raw ucx_perftest hangs) and
  nixl 1.5.2's device_list param is a no-op — per-PEER NIXL agents with
  a setenv'd UCX_NET_DEVICES per backend creation are the mechanism
  (TEMPURA_RING_SUCC_DEV/PRED_DEV; the bootstrap wire now carries TWO
  mds per rank). VOCAB PADDING landed (V' = ceil(V/world)*world — most
  vocabs are 2^k-ish and NEVER divisible by 3; pad rows' logits are
  never read: greedy bounds its scan, the sampled gather truncates).
  TP=2 CROSS-NODE over the verbs fabric (round-24's queued item):
  BIT-EXACT on Qwen3-32B-Q4_K_M, prefill 176.8s vs mono 329.7s = 1.85x,
  10.45 GiB weights/rank (the 0.5x split at scale). The 32B CANNOT run
  TP=3 (64/8 heads don't split by 3 — the Megatron head-divisibility
  wall; head padding q 64→72/kv 8→9 is the designed follow-up). Loader
  fix on the way: Q4K/Q6K shards ride get_q4k/get_q6k, not get_typed
  (the 32B Q4_K_M's shards were "missing"); tp_gate --quant loads via
  the mmap-typed loader (the f32 dequant of a 32B is 131 GB — OOM).
  **EXPERT PARALLELISM (EP round 29, 2026-12-10, branch tp-ep): the MoE
  SUBRVIERS of the qwen4exp CPU forward run EXPERT-PARALLEL over the NEW
  all-to-all collective (`crates/tp-ring/src/alltoall.rs` — the wire
  family's second protocol member; `A2aWire` over MemA2a in-process and
  the UvWire A2A extension, header+payload segments, per-direction stage
  rings + consumed acks, NO-DROP slot backpressure). BLOCK expert
  placement (NOT round-robin — the fold's f32 association breaks),
  home-rank DISPATCH with token-id headers riding the same framed
  writes, ordered-chain COMBINE with the fold INSIDE the collective
  (one f32 += per (token,expert) in ascending expert-id order — mono
  moe_ffn's exact sequence, so EP ≡ mono BIT-EXACT by construction;
  mono IS the reference), shared expert replicated, adding last. The
  persistent `A2aCtx::pending` arrival reorder buffer is LOAD-BEARING:
  phases legitimately overlap across ranks (a fast rank's combine posts
  arrive while a slow rank drains its dispatch round) — future metas
  are BUFFERED, never errored/dropped (root cause of the one fabric
  desync; found+fixed on the 35B gate). GATED on Qwen4-35B-A3B
  (UD-Q4_K_M — the ONLY EP model class per the standing DEEPSEEK BAN):
  EP=3 across the three GB10s over the verbs fabric BIT-EXACT vs mono
  at TOK=16 AND TOK=64 with greedy-chain parity
  (scripts/tp-ep/run-fabric3.sh, EP-SELFTEST-FABRIC3 for the collective,
  the tiny-config engine test for small scales). Per-rank EXPERT SHARDS
  (engine/examples/q4_shard_export): production EP ships ONE shard per
  node — the exporter expands the physical FUSED expert tensors
  (llama.cpp `blk.N.ffn_*_exps.weight` 3-D expert-major form) into
  per-expert pre-split names with GLOBAL ids, --verify gates the export
  on the loader path, --compare proved merged≡split bit-identical
  (35.17 GB / 912 tensors). Measured: prefill ~1.8x mono at TOK=16;
  VmHWM 12.0 GiB/rank vs 25.9 mono (the expert third only — the
  replicated non-MoE stack bounds subriver-only EP); load skew ±1%;
  wire ~8.4 MB/prefill-rank at TOK=16 (the m×h chain frames dominate at
  large m). EP+TP composition, EP serving, N-generic dispatch (full
  mesh only at N<=3 today), the RAM-split typed-loader fix, and
  drop/capacity semantics are the recorded follow-ups.**
  EXP+TP COMPOSITION (round 30 phase 1, 2026-12-11, branch tp-compose):
  the SAME world-ranks run attention TP-windowed AND experts EP-placed
  — `forward_qwen4_ep_tp` (qwen4.rs): windowed q|gate/k/v + per-rank KV
  + the attn_out COPY-GATHER (EpExchange::gather — a dispatch round on
  the A2A wire, NOT the ring: ring+a2a concurrency was never gated)
  with o_proj REPLICATED (mono-exact — Megatron row-parallel + ring
  allreduce changes f32 association, the documented follow-up), a
  REPLICATED indexer/routers (the identical-input invariant — no extra
  sync; the combine already lands identical bytes on every rank),
  vocab-parallel embedding/lm_head, the 11.5-GB PLE hash table in
  exact thirds, and the EMPTY ATTENTION WINDOW legalized
  (`validate_qwen4_composed_tp_ep`/`stamp_rank_composed`: the 35B's
  16 q / 2 kv heads at world 3 leaves rank 2 attention-empty — legal
  composed-only, its expert block is its work). Composed shards
  (q4_shard_export --tp) carry expert block + TP windows + the
  `tempura.tp.embedding_sliced` + explicit `{arch}.vocab_size` stamps
  (the loader's vocab_size_from_embed heuristic + the GGUF's missing
  vocab metadata — both found by the gate). GATED on the 35B across
  the three GB10s BIT-EXACT vs mono at TOK=16 AND TOK=64
  (scripts/tp-compose/run-fabric3.sh; fp e21633c7d65602f0 /
  b393d71a2f2b657a), the tiny composed gate at worlds 2 and 3, VmHWM
  9.9-10.0 GiB/rank vs mono 25.87. VALIDATION MOVED TO THE GB10s (the
  deployment arch, user directive 2026-12-11); two aarch64 findings
  routed to the kernels owner: gemma mono PANICS on aarch64
  (forward_q4k_preq k=1024, pre-existing at main) and the qwen3-0.6B
  anchor's absolute nll shifts 13154.0595 vs x86's 13156.1037 (NEON
  divergence; all four arms stay internally bit-exact).
  ROUND 30 PHASE 2 (2026-12-11, same branch): COMPOSED SERVING CLOSED —
  `TpEngineKind` (server/src/tp.rs) makes the round-26 serving
  skeleton engine-agnostic; `ComposedTpEngine` runs
  `forward_qwen4_ep_tp` over the UvWire a2a with greedy = LOCAL argmax
  (the lm_head copy-gather already lands the full logits row on every
  rank), marker-based composed detection (tempura.tp.embedding_sliced
  + qwen4 → build_tp_cluster dispatch; production ships ONE shard per
  node). GATE scripts/tp-compose/run-ep-server-fabric3.sh: the 35B
  served across the three GB10s (rank-0 HTTP on 9b99, workers on
  a772+d33b) TEXT-IDENTICAL vs the monolithic server on the five-arm
  standing discipline (greedy completions + 3-concurrent +
  completions streaming + chat + chat stream-vs-stream) + the sampled
  smoke. THE GATE'S FINDING: the "concurrent-arm divergence" was a
  RENDER artifact — the qwen4 greedy chain legitimately emits a
  specials-region EOS mid-generation (id 248044 on the 35B; the
  declared eos_token_id is a DIFFERENT id, so both engines continue
  past it; mono's completions decode() DROPS the marker, the TP arm
  rendered with keep_special) — the composed chain is bit-identical
  to mono's (17-digit TD ladders + identical lm_head top3 on every
  rank); the fix is decode() render parity in completions_tp (chat/
  stream arms KEEP specials — the think-block filter + mono-chat
  parity). The qwen4 chat arm needs enable_thinking:false at short
  max_tokens (thinking-on ⇒ content lives in reasoning_content on
  BOTH sides — equal but un-extractable). ALSO FOUND: pulp's f32 gemm
  at m==1 is n-SLICE-UNSTABLE ON X86 (fixed-dimension probe: the same
  weight rows through n=256 vs n=512 differ in bits for 133/256
  elements at m=1, ZERO at m=12 — the m=1 microkernel packs by n;
  NEON m=1 is n-consistent, which is why the 35B decode chain is
  bit-exact on the GB10s) — routed to the kernels owner with the
  NEON anchor finding; production window shards are quantized
  (mul_mat_q, n-stable). The tiny composed test gates bit-exact on
  aarch64 + a <=5e-6 ulp band at decode steps on x86. THE X925
  MEASUREMENTS (scripts/tp-compose/r30-x925-measurements.md; every
  prior GB10 CPU number was default-affinity — half the threads land
  on the 2.8-GHz A725s): mono 1.22x prefill / 1.07x decode; the
  composed WORLD-2 pair (9b99+d33b, the first world-2 real-model
  composed gate — fp e21633c7d65602f0 == the mono reference, 12/12
  rank-runs, 18.5-GB/rank shards) 1.48x prefill / 1.18x decode — the
  parallel shape gains MORE (the unpinned spread 0.156-0.291 s/step is
  the visible A725 class). The core-pinning effect transfers across
  world sizes on this evidence. R30-KANI PASS 2/2 at the tip; the
  x86 anchors on fishtank R30-ANCHOR-X86 PASS (gemma 14548.260667 +
  qwen3 13156.1037 bit-exact); the GB10 battery gates the qwen3
  anchor on its internal four-arm bits 40c9b1079d96493f (the honest
  aarch64 scope) with gemma blocked (the pre-main aarch64 panic).
  ROUND 28 (2026-12-10, branch tp-pad): HEAD PADDING closed the round-27
  model-choice wall — Megatron's `heads % world == 0` is GONE. Every
  rank runs GROUP-PRESERVING UNIFORM CEIL WINDOWS: kv_heads_loc =
  ceil(KV/world), heads_loc = (H/KV) * kv_heads_loc (the GQA ratio
  preserved by construction — the local blockwise map IS the global
  map per window; Verus padded_real_ranges_* + gqa_lands_in_rank
  prove real coverage/disjointness + the landing property). Pad slots
  are the tail rank's window suffix: q/k/v carry synthesized ZERO rows
  (all-zero ggml blocks = scale 0 = exact zeros), the attention runs
  the padded grid (finite: uniform softmax over zero pad kv rows), the
  kv cache stores the padded envelope, and o_proj/down/gate/up slice
  their REAL window prefix — pad outputs are never read downstream.
  The ring carries no padding. The quantized store raises inter_loc to
  the ggml block size (32B: 8534 -> 8704) so down k-splits stay
  block-aligned; FFN conservation stays EXACT. The reference threads
  each shard's OWN stamped dims. GATED: Qwen3-32B-Q4_K_M AT WORLD 3
  over the three-GB10 verbs fabric BIT-EXACT ×2 (fp
  a1827d1dd35fa6d2, TP-WIRE3-PIPELINE PASS; greedy 295 == mono;
  per-rank weights 7.19/7.19/6.73 GiB = +6.8% total vs mono, the
  +12.5% living only on q/k/v rows + kv-cache slots; prefill TP=3
  197.4 s vs mono 318.7 s = 1.61x; TP=2 175.9 s = 1.87x — the third
  node buys MEMORY, not prefill throughput: the ring protocol plateau),
  + the unit battery (padded==unpadded per-rank bit-exact; world-3
  non-divisible heads f32+Q8_0 bit-exact; 32B-shape validation +
  pad-only-rank rejection) + engine-nixl 358/0 + server-nixl 95/0 +
  tp-server-equivalence PASS + the 135M world-3 and 32B world-2
  standing gates byte-identical (df530471c914f3c9 / c9875dccd4c97b7e)
  + pd-quality gemma exact. HONEST: gemma-3-1b stays out at world 3
  (4 heads -> pad-only rank; the load rejection fires); a d33b
  world-3 nixl-teardown malloc_consolidate note + a GB10 32B
  MONO-quantized m=1 decode SIGSEGV (repro'd, outside the sharded
  path; see docs/status 2026-12-10) are recorded for their owners.

**tp-uverbs SPIKE — CLOSED (GO) (branch tp-uverbs, 2026-12-09): the pure-Rust /dev/infiniband/uverbs* write-ABI transport in crates/tp-ring (feature `uverbs`, zero deps) — kernel-validated control plane (12 ABI bugs fixed, kernel-source-cited), loopback probe 5/5, the hand-off CQE gap CLOSED as the mlx5 CQ pow2(entries+1) sizing bug, cross-node RUST stream GREEN over WRITE_WITH_IMM: 9.4-12.0 GB/s (best 11.95, C-libibverbs twin 12.09) + small-write completion latency 3.5 µs p50 poll / 13.2 µs event vs the ~65 µs nixl chain (~18x); verdict GO for the full pure-Rust transport round — the report + the two residual anomaly risks (R1 plain-write large-burst, R2 racy withheld tail ≥512KiB) are in docs/status/tp-uverbs-spike.md.**

**UVWIRE — criterion (c) CLOSED (branch tp-uverbs-wire, 2026-12-10): the
RingWire ON the uverbs transport — `crates/tp-ring/src/uvwire.rs` (feature
`uverbs`, zero new deps) + the gate/bench twin binary `tp-uvring`.
WRITE_WITH_IMM delivers payload AND the tag in one op: the peer's CQ IS
the arrival queue, the imm IS the notification (encode imm = (lo<<8) |
(count-1): one CQE delivers a whole merged run's tag range — round-24
coalescing natively). One bidirectional RC QP pair per neighbor (succ QP
sends data; pred QP receives imm + sends the plain 8-B acks; a single RQ
QP at N=2). The R1/R2 envelope is preserved BY CONSTRUCTION: every imm
write capped at 256 KiB / 256 segs (runs split at segment boundaries),
acks are the only plain writes (8 B, ≤16 in flight), window stays
driver-MAX_OUTSTANDING=64 — bind() fails loudly beyond. No bootstrap or
engine changes: the RDMA record [qpn|gid|rkeys] rides RankEntry md/md_p
(mixed-wire peers fail on the magic); TEMPURA_RING_SUCC_DEV/PRED_DEV pin
devices (raw uverbs routes by dgid+sgid_index, exact the way UCX never
was). GATED BIT-EXACT: the pure unit gates (imm/split_run/record,
no-RDMA); the in-process N=2 wire pair on real QPs; multi-process
loopback N=2/3/4 (UVWIRE-LOCAL PASS); FABRIC gate2 ×3 + gate3
(UVWIRE-FABRIC PASS — the N=3 checksum d20a63f0dcb8bb23 is
BYTE-IDENTICAL to the round-27 NIXL wire's, the cross-wire equivalence);
v0 limits: 2^24 segment lifetime per link (imm width — a long-lived TP
server would need it widened) and seg_elems*4 ≤ 256 KiB. NIXL stays the
DEFAULT wire; the flip is the user's call on the head-to-head
(docs/status/current.md, 2026-12-10). IF THE FLIP COMES, the designed
follow-ups are: per-peer CQ sizing (512 entries per link), the reconnect
story (QP rebind on peer restart — the wire trait has flush_grace but no
generation epochs), and comp-channel arm for blocked-wait serving
threads.**

Ternary models (BitNet-style, PrismML Bonsai) are a first-class target: the
weight path {-1,0,1} → add/sub/skip is fully decidable by Kani, making ternary
inference the flagship verification showcase.

**This file is the source of truth for agents. README.md and docs/ may lag —
when you add a crate, module, or capability, update this file in the same
commit.**

## Architecture

Twelve workspace crates plus the `tp-ring` git dep (see root `Cargo.toml`), one standalone verification
crate, five standalone `cargo oxide` tool crates, plus TLA+ specs, C
cross-validation vectors, and a Zola docs site.

```
kernel-api ──── traits only, zero impls (the verification contract)
    │
kernels ─────── all kernel implementations (CPU ref + optimized + GPU)
    │             ├─ crates/staticpar: static-partition thread pool
    │             └─ tp-ring (git dep, smgglrs-ai/collectives @ v0.2.1): the
                  collectives — chunked ring allreduce/allgather (TP) +
                  the EP all-to-all (dispatch + ordered combine) over
                  NIXL/UCX and the pure-Rust uverbs UvWire; drivers are
                  transport-agnostic (RingWire / A2aWire traits). Lives
                  in its own repo since org #7 (2026-12-26); the vendored
                  nixl-sys seam moved with it (engine + tp-fabric-smoke
                  git-dep it from there)
    │
kernel-verify ─ DualPipeline numerical comparison of kernel impls
    │
engine ──────── models, KV caches, loaders, traces, decoding strategies
    │
    ├─ model ─── HuggingFace hub download/inspect (library)
    ├─ server ── Axum HTTP library: OpenAI-compatible API + tempura
    │             extensions
    └─ cli ───── the `tempura` binary: serve, pull, list, inspect

tools/ (workspace): trace-cli (TUI trace viewer), bench (HTTP throughput),
  bench-gpu (12 GPU benchmarks: bench-real-model, bench-batch, bench-mxfp4,
  bench-e2e, bench-attn, bench-kernels, bench-speculative, bench-quality,
  bench-decode-ops, bench-perplexity, bench-mmlu, ppl-gate-join,
  bench-gate-join), compare
  (server-vs-server),
  integration, fp8-sim (CPU-side precision-class simulation harness: runs the
  MMLU/logit-band comparison with e4m3 round-trips injected into the real
  quantized forward — 2026-11-18 negative result recorded in docs/status:
  e4m3 activations fail the MMLU gate at 90.8% agreement; use it to test any
  future activation/weight precision class BEFORE building kernels)
tools/ (standalone, cargo oxide): oxide-gemv (Q2_0), oxide-gemv-q4k,
  oxide-gemv-q6k, oxide-decode-attn, mxf4-gemv (cute-rs SM120a test)

verus-verified/ (standalone, own toolchain — NOT in workspace)
tla/ (TLC model checking), tests-ggml/ (C-generated reference vectors),
docs/ (Zola site, deployed by .github/workflows/pages.yml)
```

- **kernel-api/** (`tempura-kernel-api`, ~700 lines) — Kernel traits:
  `Attention`, `MatMul`, `MatMulQ`, `RMSNorm`, `LayerNorm`, `RoPE`, `Sampler`,
  `AllReduce`, `KvCacheCompressor`, `GuidedDecoder`, `DeltaNet`. Plus the shared
  verification contracts: `VerifiedKvCache`, `VerifiedPageAllocator`,
  `VerifiedBlockTable`, `VerifiedSession`, `VerifiedPrefixCache`,
  `VerifiedDeltaNetState` (well-formedness specs implemented by both real
  structs and the Verus crate) and `VerifiedEquivalent<Ref>` (dual-channel
  numerical equivalence: optimized kernel must cite the proof bounding its
  error vs. the reference).

- **kernels/** (`tempura-kernels`, ~94k lines) —
  - CPU reference: `attention.rs`, `rmsnorm.rs`, `rope.rs`, `matmul.rs`,
    `sampling.rs`, `layernorm.rs` — clean, provable versions.
  - `ggml/` (~31k lines): direct Rust translation of llama.cpp's CPU backend,
    file-by-file with C source line references (`ops_llama*.rs` ↔ ops.cpp,
    `repack_llama*.rs` ↔ repack.cpp, `flash_attn_llama.rs`, `iq_tables.rs`;
    `quants_llama.rs` ↔ arch/x86/quants.c (AVX2), `quants_llama_neon.rs` ↔
    arch/arm/quants.c (aarch64 NEON+dotprod, runtime-detected; the full
    alias list ported 2026-12-24: q4_K/q6_K/q4_0/q8_0/q5_K/q3_K/q2_K/
    q4_1/q5_0/q5_1/q2_0/q1_0 — no generic-scalar aliases remain);
    `quants_llama_sve.rs` ↔ arch/arm/quants.c (aarch64 SVE VL=128 +
    MMLA, inline asm! — stdarch has no SVE module on the pin — one
    instruction per ACLE call; the #47 item-c round 2026-12-26: 8 nrc==1
    SVE branches + q4_1 NEON-MMLA + q4_K/q6_K SVE-MMLA nrc==2 + the
    mul_mat_q 2x2 tile seam; the 2026-12-26 redesign round adds
    llama.cpp's own q4_K/q6_K NEON-MMLA `#elif` bodies as the nrc==2
    FIRST tiers (measured on gx10-d33b vs the 4x-nrc1 route: q4_K
    1.25-1.27x, q6_K 1.56-1.59x — the SVE-MMLA tiers stay landed as the
    second) and re-enables the q4_K seam arm (the seam batches
    Q4_0/Q4_1/Q4K/Q6K on even m/n); case-256/512 UNPORTED — the GB10s'
    SVE is 128-bit max, fail-closed; the nrc==2 attribution bisect
    chain is TEMPURA_NO_NEON_MMLA → TEMPURA_NO_SVE →
    TEMPURA_NO_MMLA).
    All ggml quant formats incl. IQ* importance-matrix quants.
    The never-wired completeness-wave translations (~26.8k lines:
    threadpool `cpu_llama*`, tinyBLAS `sgemm_llama*`, `simd_*`,
    `ops_llama2..9`, dead repack variants, `mul_mat_llama`,
    `quants_llama_{scalar,avx512}`) were DELETED 2026-12-09 per the
    ggml-displace audit (zero references at any commit); `iqp_llama.rs`
    (IQ panel) + `quants_llama_avx.rs` (IQ/MXFP4/NVFP4 SIMD) are kept as
    future-wave reference.
     `tiled/` (2026-12-10, waves IQ-0+IQ-1): the IQ tiled/panel wave —
     the shared const-generic tile structs + per-format scalar unpackers
     (IQ4_XS + the grid family, IQ-0), and since IQ-1 the DRIVER +
     MICROTILES: `driver::mul_mat_q_tiled` engages from
     `ggml::mul_mat::mul_mat_q`/`_preq` behind the fall-through contract
     (IQ4_XS, m>=8, k%256==0, x86-avx2; bisects TEMPURA_NO_TILED_MM /
     TEMPURA_NO_TILED_AVX2), macrotile windows in par_run, per-thread
     thread_local TiledWs; the scalar reference microtile
     (`microtile.rs`, upstream's exact fold) + the AVX2 sign-trick
     production arm (`microtile_avx2.rs`, bit-exact vs llama.cpp's own
     tiled dst on the C probe); the flagship Verus slab-sum equivalence
     + `kernel-verify`'s compare_gemm carry the verification story
     (docs/iq-tiled-design.md is the constitution).
  - `tl2.rs` (~3.2k lines): bitnet.cpp TL2 LUT-GEMM translation (ternary
    triplets, AVX2 shuffle lookup, i16 accumulation); I2S packing in
    `quantized.rs` (~10.3k lines, 95 public fns).
  - `mxfp4.rs`: native MXFP4 (E2M1 + UE8M0 power-of-2 block scales) quant.
  - GPU: `cutile_*.rs` (cuTile JIT kernels), `oxide_*_host.rs` (rustc-codegen
    -cuda PTX loaders), `q4k/q6k_*_ptx.rs` (hand-written sm_120a PTX),
    `gpu_capabilities.rs` (runtime feature dispatch), `kv_scatter_write.rs`.
  - `deltanet.rs`: gated delta rule (linear attention) recurrent + chunked.
  - `cutile_hadamard.rs`: GPU FWHT + signs + scale (prism.hadamard, Bonsai 2
    folded weights) — log2(B) butterfly stage kernels, bit-equal to the CPU
    reference (probe-gated; fishtank-only, needs the CUDA toolkit).
  - `cutile_deltanet.rs`: GPU GDN op chain (gates/conv1d+hist/post-conv/
    ROW-PARALLEL recurrence/norm+z) — the device twin of
    engine/src/deltanet_host.rs, probe-gated vs the CPU reference.
  - `cutile_mla.rs`: batched MLA kernels — the all-heads k_b absorb /
    v_b up-projection (one launch per layer per op, strided typed-width
    gather views) and the FUSED two-slice paged flash attention
    (QK partials summed pre-softmax, latent-only V/out).
    folded weights) — log2(B) butterfly stage kernels, bit-equal to the CPU
    reference (probe-gated; fishtank-only, needs the CUDA toolkit).
  - `turboquant.rs`: KV-cache compression. `moe.rs`, `guided.rs`,
    `sampler_chain.rs`, `thread_pool.rs`, `inference_pool.rs`.

- **crates/staticpar/** (`staticpar`) — static-partition thread pool:
  spin-then-condvar hybrid (llama.cpp `ggml_graph_compute_poll_for_work`
  pattern), epoch GraphBarrier, raw-pointer graph dispatch. Used by kernels
  for decode GEMV parallelism.

- **tp-ring** (git dep `smgglrs-ai/collectives`, tag `v0.2.1`; extracted
  from this workspace org #7, 2026-12-26) — the collective engine: the
  chunked ring allreduce/allgather (TP, rounds 22-28, `RingWire` over
  NIXL/UCX + the pure-Rust uverbs UvWire) AND the EP all-to-all
  (`alltoall.rs`, round 29: block expert placement, framed dispatch
  groups, the ordered-chain combine, `A2aWire` + MemA2a in-process
  transport; the `A2aCtx::pending` arrival reorder buffer is
  load-bearing — phases overlap). Gate/bench binaries: `tp-ring`,
  `tp-uv`, `tp-uvring` — they build in the crate repo; the engine rides
  these wires behind `engine::ep::EpRun<W>` (all A2aWire) and kernels'
  `RingAllReduce<S>`. Its Kani harnesses + SKIP table verify in the
  crate repo's CI (the org reusable kani-matrix); its loopback/fabric
  gate scripts live there too (`scripts/run-local.sh`,
  `run-fabric.sh`, `run-gb10-pipeline.sh`).

- **kernel-verify/** (`tempura-kernel-verify`, ~2.3k lines) —
  `DualPipelineRunner`: runs two kernel implementations on identical inputs,
  grades error vs. tolerance into `Compiled`/`Tested`/`Proven` tiers, emits
  JSON `VerificationReport`s. Includes the `verified_equivalent_registry`
  test — the checklist that fails when a new optimized `MatMulQ` lacks a
  `VerifiedEquivalent` impl. GPU-vs-CPU comparisons under `cutile` feature.

- **engine/** (`tempura-engine`, ~31k lines) —
  - `config.rs`: `ModelConfig` maps 31 HF `model_type`s onto 7 architecture
    families (Llama — incl. qwen*/mistral/yi/bitnet/deepseek — GPT-2, Phi,
    Gemma, Falcon, MPT, DeepSeek-MLA) with per-family quirks: Gemma offset-RMSNorm +
    embedding scale + logit softcapping, Phi parallel attn+FFN, MPT ALiBi,
    QK-norm, partial RoPE, sliding window, YaRN/NTK/LLaMA-3 rope scaling,
    MoE (n_experts), and hybrid `LayerKind::Attention|DeltaNet` layers.
    The DeepSeek family (deepseek2/kimi_k2: V2-Lite/V2/V3/R1/K2) carries
    `MlaConfig` + `DeepSeekMoeConfig` (latent dims, MoE shape/gating) and
    forces the MQA-shaped latent KV cache.
  - `mla.rs`: Multi-head Latent Attention CPU reference (llama.cpp
    deepseek2.cpp absorbed semantics: the YaRN mscale chain, Norm-mode
    rope on the qk_rope portions, per-head k_b absorb + MQA attention
    over the latent rows + v_b up-projection; unit tests prove absorbed
    == decompressed).
  - `model.rs` (~11k lines): `TransformerModel<A,N,R,M,S>` forward paths —
    f32, quantized GGUF, BitNet persistent-thread decode/prefill (zero heap
    allocs in the layer loop). `CutileInferenceWrapper` for GPU.
  - `kv_cache.rs`: F32/F16 KV (F16C SIMD), `PagedKvCache` + `BlockTable` +
    `PageAllocator`, `Fp8PagedKvCache` (e4m3), `SharedPrefixCache` (hash
    prefix reuse), `KvCacheTransfer` for disaggregation.
  - `gguf_loader.rs`: full GGUF v3 parser, all ggml types + bitnet.cpp
    TQ1_0/TQ2_0/I2S + PrismML Q1_0/Q2_0 custom ternary (see below).
  - `speculative.rs` (target+draft), `multi_token.rs` (Medusa heads),
    `disaggregated.rs` (`PrefillWorker`/`DecodeWorker` traits +
    `SessionTransfer`), `net_transfer.rs` (p24 network KV transfer:
    page-granular SessionTransfer protocol, out-of-order `PageAssembler`,
    ROUND 15 (2026-12-07, branch pd-zerocopy): the ship path serializes
    pages straight from source memory — `TransferEndpoint::send_page`
    takes borrowed payload slices (`send_transfer_pages`/
    `send_paged_cache_pages` iterate a SessionTransfer / pool pages in
    place, byte-identical to the owned-page path by the shared frame
    writer; the server's prefill role ships directly from the transfer,
    killing the per-request PagedKvCache staging + page-split clone
    passes; `PagedPageAssembler::insert` no longer clones), and an
    OPT-IN zero-copy multi-desc flush (`TEMPURA_NIXL_ZC=1`,
    `NixlSender::zc_register`/`send_page_zc` — nixl pairs descs BY
    INDEX, receiver unchanged, bit-exact-gated) is a measured NET LOSS
    on BOTH nixl 1.3 (per-desc UCX puts) AND nixl 1.5.2 with
    `NIXL_UCX_SGL_ENABLE=1` (SGL verified engaged via the plugin's
    debug log; the desc storm does NOT collapse on loopback tcp/sm —
    2026-12-07, round 17: 8-KiB serving pages 0.14-0.66 GB/s vs
    2.1-3.0 staging; only the 512-MiB/128-KiB-page shape edges ahead,
    3.77 vs 3.40 GB/s; ROUND 18 (2026-12-07, branch pd-stride) CLOSED
    the stride-desc/coalesced-pool lever with source + measurement:
    the pool is ALREADY one contiguous allocation per layer, nixl
    1.5.2 expands non-dense stride runs to one backend desc per block
    (the UCX plugin never sees stride geometry), the wire format's
    interleaved 21-B heads bound any zero-copy layout at >=2
    descs/page, and the measured best-case fused layout (2 descs/page,
    `--zc-mode fused`) loses to staging at every shape on both stacks
    while the one-desc ceiling (`--zc-mode single`) is only ~1.3x
    staging — the staging accumulator stays the ship path, verdict in
    UPDATE 18),
    loopback endpoint — always compiled; PAGED path (2026-12-04):
    `paged_to_pages`/`PagedPageAssembler`/`PagedSessionReceiver` ship a
    PagedKvCache session's logical blocks and hydrate them into a fresh
    PagedKvCache with the BLOCK TABLE as the out-of-order absorption
    point — conservation `allocator.in_use() == arrived_pages`,
    e2e-token-identical to the monolithic path; MULTI-SESSION (2026-12-05,
    round 7): the SessionHeader carries a `session_id` (52-byte wire
    prefix) and `MultiSessionAssembler<A>` routes ONE shared arrival
    stream (one sender, sessions flushed back-to-back, SeqTracker-gated
    order) into per-session assemblers — generic over a `SessionPageSink`
    trait so the contiguous and paged twins share the routing),
    `nixl_backend.rs` (feature
    `nixl`: the NIXL/UCX byte-mover over the `nixl-sys` git dep — the
    vendored seam's one home is the tp-ring crate repo (org #7); semantics
    live in net_transfer.rs above it — incl. `SeqTracker`, the round-6
    multi-flush sequencing/dedup tracker; the byte-mover's arena is
    DOUBLE-BUFFERED `[slot0|slot1|ack word]`, flushes are seq-numbered,
    and the sender blocks on the ack word (remote NIXL Read) before
    reusing a slot — back-to-back flushes are safe, one sender per
    receiver; SENDER RECONNECT (round 16, v3 protocol): the metadata
    exchange grants an EPOCH GENERATION per sender lifetime (the Tcp
    sidecar accepts and serves the announcement to EVERY connecting
    sender — serve-once is gone; announcement wire v3 appends u64 gen,
    v2/legacy decode as 0), flush notifications carry "gen:seq:len",
    a newer generation at the receiver RESETS its SeqTracker (a dead
    sender's late in-flight flushes are dropped, never re-applied),
    and the ack word packs `(gen<<32)|applied` — strictly monotone
    lexicographically (Verus-proven), so a reconnecting sender (gen
    >= 2) waits for `(gen,0)` before its first flush and a stale
    pre-epoch word can never license a write; recovery semantics:
    unarrived/unconsumed pages of the dead sender are LOST, the
    client retry re-ships; the arena size is ADAPTIVE (round 9): a receiver built
    with a model config derives its slots from the model's worst-case
    session (`net_transfer::session_stream_bytes` at max_seq_len, exact
    header+framing+payload arithmetic, Kani-verified), floored at
    64 MiB, capped at TEMPURA_NIXL_ARENA_MAX_MB (default 1 GiB);
    TEMPURA_NIXL_ARENA_MB still pins outright; `KvCache::to_transfer`
    up-converts
    f16/compressed storage losslessly — the GGUF serving path is f16 KV.
    FAST PATH (round 14): the wire codec is ONE bulk byte copy on LE
    hosts (bit-identical to the per-element LE codec by construction;
    index-loop arms kept for BE + Kani), and the DRAM sender accumulates
    the framed stream DIRECTLY inside one geometrically-grown registered
    staging buffer (registration once per growth, not per flush; the
    sender poll loops back off adaptively from 50 µs) — e2e DRAM
    transfer 0.5-1.6 → 1.8-2.4 GB/s, 1 MiB flush 2.5 → 0.7 ms.
    VRAM PATH (round 10, feature `nixl-vram` = nixl + cuda-core):
    `VramBuffer` (a cuda-core DeviceBuffer registered as MemType::Vram)
    + `NixlSender::new_with_staging(.., StagingMem::Vram)` — the sender
    stages each flush's stream in GPU memory and the NIXL Write moves it
    device→host through UCX-CUDA into the UNCHANGED DRAM arena (receiver,
    ack word, SeqTracker untouched); needs a UCX built WITH CUDA
    (fishtank: ~/.local/ucx-cuda 1.23.0 + ~/.local/nixl-cuda; the DRAM
    prefixes ~/.local/{nixl,ucx} stay the defaults for every other
    gate); gate `scripts/pd-vram-transfer.sh`, bit-exact); REVERSE
    DIRECTION (round 11): `NixlReceiver::new_vram(..)` places the
    arrival arena in GPU memory (announced MemType::Vram) with the ack
    word in a SEPARATE DRAM registration — the MdExchange announcement
    carries arena addr/len/mem-type + ack addr (wire v2, legacy decode)
    and a DRAM sender Writes host→device through UCX-CUDA; the receiver
    parses each notified slot after a D2H copy (cuda-core — the v1
    limit; zero-copy device-resident parsing is the follow-up); the
    same gate runs VRAM→DRAM, DRAM→VRAM, VRAM→VRAM, all bit-exact),
    `dual_pipeline.rs`, `prefix_cache.rs`, `ep.rs` (the EP run bridge:
    `EpExchange`/`EpRun<W: A2aWire>` over the tp-ring all-to-all —
    dispatch/combine for `qwen4::moe_ffn_ep`, the bit-exact EP MoE
    sublayer), `lora.rs`,
    `eval.rs` (llama.cpp-compatible corpus perplexity), `tool_call.rs` (hermes/mistral/llama3 parsers + template auto-detect),
    `tokenizer.rs` (HF tokenizers + GGUF-metadata extraction + chat
    templates), `trace.rs`/`trace_diff.rs` (first-class traces),
    `cutile_gpu_forward.rs` (~6.7k lines, CUDA-graph decode).

- **model/** (`tempura-model`) — HuggingFace hub download/inspect library
  (`pull`, `list`, `inspect` format/arch detection; consumed by the CLI).
  Model store at `~/.cache/tempura/models` (XDG cache via `dirs::cache_dir()`,
  `XDG_CACHE_HOME` respected — same root the gpu-remote workflow uses).
  ORG #6 (2026-12-27, home AMENDED 2026-12-28): fetch is DELEGATED to
  model-hub (the org model-fetch crate, git-dep'd from
  smgglrs-ai/model-hub @ tag v0.1.3 — the amended home ruling; the org-wide 2026-12-30 adoption ruling
  graduated it out of noren, shedding the navra- prefix) behind
  `model/src/hub.rs`'s
  adapter — do NOT re-add fetch/HTTP code here; the store layout
  (paths, manifest.json bytes, pull file-set) is a pinned byte-contract
  under the golden suite in `model/src/hub.rs` +
  `docs/org6-model-fetch-consolidation.md`.
  On fishtank, large/new model downloads go to **`/data/models`** (3.7TB
  NVMe mount; it holds Bonsai-27B-gguf, BF16 conversions, mmproj files) —
  reference its paths directly; the home cache stays valid for reads.
  NEVER stage models (or other multi-GB files) in `/tmp` — on fishtank
  OR the laptop: both `/tmp` mounts are tmpfs (RAM-backed) — a model
  copied there consumes host memory directly and can OOM the box (the
  2026-11-28 laptop OOMs were exactly this: 9.4 GB of Bonsai GGUFs in
  /tmp/opencode/models). Model downloads/staging live on `/data/models`
  (fishtank) or the model cache — never /tmp, never /tmp/opencode.

- **server/** (`tempura-server`, ~4.2k lines, library) — Axum. OpenAI-compatible:
  `/v1/chat/completions` (SSE streaming, `stream_options.include_usage`,
  `seed`, `max_completion_tokens` alias, logprobs, n, penalties, tools,
  `response_format` json_object/json_schema, guided decoding wired into
  `tool_choice`), `/v1/completions`, `/v1/models`, `/v1/responses`,
  `/v1/embeddings`, `/tokenize`, `/detokenize`. tempura extensions:
  `/tempura/v1/traces` (query/delete), `/tempura/v1/replay` (deterministic
  replay), `/tempura/v1/compare` (DualPipeline), `/tempura/v1/verified`
  (verification status), `/tempura/v1/schema`, `/tempura/v1/debug/logits`.
  Ops: `/metrics` (Prometheus: TTFT, ITL, queue depth, KV usage), `/health`,
  `/health/inference` (black-box priority inference), `/ready`, `/props`,
  API-key auth (`--api-key` / `TEMPURA_API_KEY`), per-request timeouts,
  graceful shutdown. Inference runs on a dedicated engine thread
  (`engine_task.rs`, mpsc-fed) with 512-token chunked prefill;
  PD COORDINATOR MODE (2026-12-04 round 5b, hardened 2026-12-05 round 7,
  feature `nixl`):
  `--pd-role prefill|decode` + `--pd-peer` (+ `--pd-sidecar` on decode)
  runs the server as a disaggregated worker — the client talks to the
  DECODE-role server's /v1/completions AND /v1/chat/completions
  (non-streaming + SSE streaming, n=1, greedy or seeded sampling, CPU
  only); decode triggers the prefill worker over the internal
  /tempura/v1/pd/prefill route and hydrates the session KV over
  NIXL/UCX (`server/src/pd.rs`). ROUND 7: MULTI-SESSION — up to
  PD_MAX_SESSIONS=8 concurrent clients (503 past the cap), each request
  pairing with one prefill handoff keyed by a session id on the wire;
  the decode role runs a persistent hydrator thread owning the ONE
  NixlReceiver (its MdExchange::Tcp sidecar serves metadata exactly
  once), the prefill role serializes handoffs through its single
  persistent NixlSender; the PAGED transfer path (prefill stages into a
  PagedKvCache, hydrate via MultiSessionAssembler<PagedPageAssembler>,
  decode materializes PagedSession::into_transfer — paged-resident
  decode is the recorded follow-up); QWEN4 + HYBRID STATE TRANSFER
  (2026-12-08, branch pd-qwen4, round 20): sessions carrying non-KV
  state (qwen4 QSA idx_raw/idx_pooled pools, PLE conv history + token
  window, GDN recurrence states + conv1d histories) ship it as ONE
  extra STATE PAGE after the KV pages (PageId layer u32::MAX, f32-bit-
  carried word codec, bit-exact by construction; header discriminates
  via the block_size high bit — legacy headers decode unchanged); the
  decode side rebuilds the live session state and fails LOUDLY when
  required state is absent at position>0; qwen4's paged arm
  materializes the contiguous cache (its CPU forward is
  contiguous-only); q4_graph is process-local (re-captured decode-side,
  never transferred); `--pd-role` with --device cuda fails cleanly at
  startup (the PD decode loop is the CPU CpuModel forward —
  GPU-resident PD decode is the recorded follow-up); GATED
  bit-exact vs mono on tiny-config (contiguous+paged engine tests) AND
  the real Qwen4-35B-A3B UD-Q4_K_M (pd_eval 4 chunks, all four arms
  nll 1741.468157 bits 409b35df64838b2a, 0 NaN) + the server-level
  scripts/pd-server-equivalence-qwen4.sh; DeltaNetStateTransfer now
  carries conv_states (hybrid models' GDN conv history); streaming emits prefix-delta chunks
  so the concatenated stream equals the non-streaming text exactly
  (gate `scripts/pd-server-equivalence.sh`: single + N-concurrent +
  streaming + chat parity vs the monolithic server; QUALITY gate
  `scripts/pd-quality.sh` — round 8: teacher-forced wikitext-2 ppl where
  every chunk's KV crosses the wire between prefill and scoring,
  gemma-3-1b/qwen3-0.6B, all four arms loopback/paged/nixl/nixlpaged
  BIT-EXACT vs the monolithic nll, 0 NaN). Default (no
  flags) = monolithic. PERFORMANCE benches (round 12, measured story
  in docs/status UPDATE 12): `scripts/pd-bench.sh
  local|vram|crosshost` (KV-transfer bandwidth via
  `engine/examples/nixl_bench.rs`: framing/flush/e2e GB/s per stream
  size, DRAM + all three VRAM shapes + laptop→fishtank over the LAN),
  `scripts/pd-bench-serving.sh` (mono-vs-PD TTFT/decode via tools/
  bench — NOTE its synthetic prompt under-tokenizes on SPM/BPE) and
  `scripts/pd-bench-ttft.sh` (token-calibrated TTFT A/B + prefill-
  route decomposition). ROUND 13 (server polish): the hydration
  timeout is DERIVED per request (120 s floor + 250 ms/token
  prefill allowance + the KV wire time at a conservative 8 MiB/s
  floor; `--pd-hydration-timeout <secs>` pins it) — the round-12
  hard limit (prefill > 120 s failed where mono succeeded) is
  GONE, gated by `scripts/pd-timeout-regression.sh` (the
  ≥2000-token prompt SUCCEEDS and matches mono; a tiny pinned
  budget fails FAST with the knob named via the transfer-floor
  check, and a budget a small prompt outlasts times out at the
  waiter with the knob named); PER-SESSION ERROR ISOLATION in the
  hydrator (a corrupt flush/rejected page fails only its session —
  attributable because framing is header-first and the receiver
  delivers a corrupt flush's pre-corruption events; infra-level
  backend errors stay global); SENDER RECONNECT (round 16,
  replaces round-13's permanent poison: a failed ship drops the
  sender; the NEXT handoff eagerly reconnects a fresh NixlSender
  BEFORE the prefill forward — the decode role NEVER restarts, its
  sidecar serves the announcement to every connecting sender, and
  the new sender's EPOCH GENERATION resets the receiver's
  SeqTracker; the ack word packs (gen<<32)|applied so a stale
  pre-epoch word can never license a write — recovery = client
  retry, gate `scripts/pd-reconnect.sh` (real kill -9 of the
  prefill role, between requests AND mid-request));
  `--pd-vram-arena` (feature
  `nixl-vram`, forwarded through server+cli) puts the decode
  role's arrival arena in GPU memory, gated by
  `scripts/pd-server-equivalence-vram.sh` (the CUDA-prefix
  variant of the equivalence suite). ROUND 16 (2026-12-07, branch
  pd-paged-decode): **PAGED-RESIDENT DECODE LANDED** — the decode role
  consumes the hydrated PagedKvCache DIRECTLY (no
  `PagedSession::into_transfer` materialization):
  `par_attention_decode_paged` (kernels) is the bit-exact paged twin of
  the m=1 decode attention (same values, same op order, block-table row
  addressing; Kani-gather bounds harness); `forward_quantized`'s generic
  attention arm runs it at m=1 and a per-call gather at m>1 (bit-exact
  through the unchanged dispatch); f16-storage models (use_f16_kv —
  gemma-3-1b!) round every locally-appended K/V row through the cache's
  exact f16 conversion before the paged append (`f16_storage_roundtrip`)
  — without it the paged pool held raw f32 and near-tie tokens flipped
  ~14 steps in (found by pd-server-equivalence); the server decodes via
  `decode_from_paged_sink`/`InferenceSession::from_paged_session`, and
  pd-quality's paged/nixlpaged arms SCORE paged-resident (HydratedSession
  enum in net_transfer). Gates: pd-server-equivalence PASS,
  pd-quality gemma 14548.260667 / qwen3 bit-exact all arms, engine
  f32+f16-class bit-exact tests, Kani green. Measured: the
  materialization (28 ms @ 353 tokens / 71.7 MiB, 145 ms @ 2048 /
  416 MiB, ~0.35-0.42 ms/MiB) leaves the hydration critical path and the
  contiguous copy's MEMORY (one full KV duplicate per session) is gone;
  the decode twin measured 0.67-0.75x the contiguous kernel's time at
  gemma decode shapes (no regression). v1 scope: the generic attention
  arm only (MLA/bitnet configs assert; the fused graph-decode path is
  contiguous-only — untouched).
  `batch.rs` `BatchScheduler` does slot allocation, priority preemption,
  preemption-requeue, prefix matching.  KV-pool pressure handling
  (2026-12-09, branch livelock + 2026-12-10 swapfix): growth headroom
  is best-effort (exact-need fallback; the 2x target capped at the
  pool total), all pool-pressure gates are CONTIGUITY-AWARE (largest
  free run, not the page count), admission yields to swapped
  sequences and carries an aggregate oversubscription guard
  (residents finish before new resumes — queueing, not thrash — with
  a SOLO FLOOR: no residents ⇒ a swapped session resumes whenever its
  run fits; without the floor the 768-token headroom term alone
  starved every swapped session on pools smaller than want+headroom —
  the 2026-12-10 kv-swap regression, guard extracted pure +
  unit-pinned), runs allocate worst-fit (from the
  largest free run), un-fittable requests fail fast with a clean
  error, and a stall timeout (TEMPURA_ENGINE_STALL_TIMEOUT_SECS,
  default 300) turns any remaining no-progress state into a clean
  503/SSE-error instead of an infinite hang (EngineEvent::Error).
  tla/BatchScheduler.tla models the failure edges (Reject /
  FailWaiting / failed set; AllEventuallyResolved liveness) and
  (2026-12-10, branch compact) the CONCRETE page universe: owner[p]
  per page, HETEROGENEOUS run classes (a uniform length made every
  fragmentation state victim-immovable -- TLC action coverage came
  back Compact 0:0, the vacuity the coverage check exists to catch),
  contiguity-gated Admit/SwapIn, the COMPACT action (relocate one
  live run, strictly-increasing LargestFreeRun -- WF(CompactAction)
  restores Admit/SwapIn enabledness wherever a compacting move
  exists; FailSwapped is the swapped-tier stall-timeout arm), all
  TLC-checked (274,614 states, both liveness + conservation
  invariants clean; Compact 4104 / FailSwapped 360 firings).
  COMPACTION (2026-12-10, branch compact -- the livelock round's
  "fragmentation still occasionally defers a growth" follow-up):
  PageRunAllocator::plan_compaction (pure, unit-pinned, the core
  Kani-verified) picks the SMALLEST relocatable live run with a hole
  that fits it and a strictly-coalescing yield (post-move largest
  run >= need); the engine executes it via alloc_pages_exact +
  CutileKvCache::relocate_to (stream-ordered D2D of the live prefix,
  between forwards -- no kernel observes a half-moved run; the
  capacity_gen bump re-captures graphs).  Trigger: the exact
  deferral signature (need <= free-page count, largest contiguous
  run < need) on the growth, admission-requeue, and swap-in paths,
  COST-AWARE: only after TEMPURA_KV_COMPACT_AFTER (default 1)
  consecutive deferrals -- one deferral tick is cheaper than a copy;
  TEMPURA_KV_COMPACT_MAX_MB caps the victim copy budget (default
  1024); TEMPURA_NO_KV_COMPACT=1 bisects.  Telemetry: [compact] log
  lines (bytes, us, GB/s) + sched-debug counters.

- **cli/** (`tempura`) — the `tempura` binary: `serve` (delegates to
  tempura-server's `run_server`), `pull`/`list`/`inspect` (tempura-model).
  Forwards `cuda`/`cutile`/`otlp`/`openmp` features to tempura-server; builds
  with `cargo build -p tempura`. API-visible identity strings
  (`system_fingerprint`, `owned_by`, OTel `service.name`) are `tempura`.

- **verus-verified/** (standalone, own `rust-toolchain.toml`, stable 1.96.0) —
  deductive proofs for ALL inputs. 84 modules, 640 proof functions. Re-declares
  critical structures in `verus!{}` blocks with specs; proves indexing safety,
  struct invariants, state machines, GQA mapping, causal masking, tensor
  parallel sharding, FP8/f16 encodings, BitNet TQ2/I2S packing roundtrips,
  MXFP4 bounds, end-to-end composition. Drift detection vs. source structs in
  `run-verus.sh`.

- **tla/** — TLA+ specs checked with TLC: `BatchScheduler.tla` (KV slot
  conservation, no double-schedule, no starvation liveness; the
  2026-12-09 failure edges: Reject/FailWaiting/failed set +
  AllEventuallyResolved — completes-or-fails, matching the engine's
  stall timeout + un-fittability fast-fail),
  `SpeculativeDecoding.tla`, and `KvTransfer.tla` (the p24 network KV
  transfer state machine: page conservation, no double-count, no early
  hydration, fail→re-prefill fallback; liveness arm under
  `KvTransferLiveness.cfg` — WF on ship-new/deliver-new/re-prefill,
  TLC-checked clean 2026-12-05).

- **tests-ggml/** — `gen_test_vectors.c` runs against real llama.cpp to
  produce reference binaries (Q4_0/Q4K/Q6K/IQ4XS/IQ4NL quantize/dequant/dot,
  RoPE cos/sin) consumed by Rust cross-validation tests via
  `run_crossval.sh`.

- **docs/** — Zola site with a full curriculum (math → hardware → kernel math
  → verification → serving); deployed by CI (`pages.yml`).

Scale: 174 first-party Rust files, ~142k lines (workspace crates + tools;
excludes all `target/` dirs with their generated cuda-bindings, and
`.claude/worktrees/` copies), plus 80 Verus proof modules (~13.6k lines).
2,627 commits on main. CI: `kani.yml` (Kani 0.67.0 on
every PR/push), `pages.yml`. HISTORY (2026-11-10/11): kani.yml had
NEVER passed before -- 0/210 green. Two root causes, both fixed:
(1) absolute /home/... path deps on cuda-oxide made every CI cargo
invocation fail in 0s (cargo resolves optional path-dep manifests
even with features off) -- fixed with relative sibling paths +
a cuda-oxide checkout step in the workflow; (2) three engine
harnesses had symbolic loop bounds (gguf_dequant_q4_0/q8_0_block_size,
dequant_i8_group_indices_in_bounds -- >116 min EACH locally,
#[kani::unwind] bounds took them to 2-5 s). First green run: 219
(2026-11-11), all 25 engine harnesses verified. Workflow shape:
dorny/paths-filter (docs-only pushes skip everything; kernels changes
run both kernels+engine; pure engine changes skip kernels), kernels
as one ~100-min job, engine as singleton-shard matrix jobs enumerated
from #[kani::proof] greps by a plan job (self-maintaining: new
harnesses cannot be silently skipped; empty enumeration hard-fails).
The 2026-11-05 --ignore-global-asm fix was only ever validated
locally.

## Key Design Decisions

1. **Kernel traits as the verification contract.** Engine code is generic over
   kernel implementations. The SAME trait contract is implemented by CPU (for
   verification) and GPU via cuda-oxide (for production). Kani proves both
   adhere to the contract.

2. **NVIDIA GPUs via cuda-oxide are the production target.** CPU reference
   implementations exist for testing, Kani verification, and DualPipeline
   comparison — not as the production backend. Two complementary GPU paths:
   - **cuTile JIT** — tile-DSL kernels compiled at runtime: RMSNorm, RoPE,
     flash attention, elementwise, quantized GEMM, MXFP4 tensor-core GEMM.
   - **rustc-codegen-cuda (oxide)** — hand-optimized kernels compiled with
     `cargo oxide build`: Q2_0/Q4K/Q6K decode GEMV (warp-shuffle reductions,
     dp4a), decode attention. Feature flag: `oxide-gemv`.
     **Upstream backend** (`cuda-oxide/crates/rustc-codegen-cuda`,
     toolchain 1.99.1, has dp4a + libm-to-libdevice). Building any crate
     with `#[verify]` Lean obligations (currently oxide-gemv-q4k) also
     requires Lean 4 on PATH: install elan (`curl -sSfL
     https://elan.lean-lang.org/elan-init.sh | sh`) and `elan default
     stable` so `lake` resolves -- otherwise the build fails with
     "lean verifier: could not locate `lake`" (hit on the GB10 host,
     2026-12-01). The old fork
     (mma.sync, invariant.load) was dropped 2026-10-29: no tempura
     kernel used the fork-only features. DIVERGENCE POLICY (org #10
     R2, 2026-12-30): the KERNEL CODEGEN stays divergence-free --
     tempura builds all oxide crates with the upstream backend (the
     last fork-only codegen dependency, the `vec_width` optimization
     hint on the three cutile GEMV kernels, was removed 2026-11-10;
     oxide-gemv/Q2_0 validated PTX byte-identical to the fork-built
     one, self-tests exact; the untracked fork backend at the
     cuda-oxide repo root (crates/rustc-codegen-cuda) is dead
     weight) -- but the FORK ITSELF is the pinned dependency source:
     the capture-tolerance patches (v2 process-wide capture gate +
     v3 completion::quiesce, 2026-12-07) are load-bearing for every
     CUDA-graph path and exist ONLY on the fork (upstream submission
     pending), so tempura git-deps `smgglrs-ai/cuda-oxide` @ tag
     `v2026.12-capture` (fork main + the patches; the tp-ring pin
     pattern). The sibling path deps that preceded it were the org #7
     anti-pattern (CI resolved UNPATCHED upstream; local builds
     resolved whatever branch happened to be checked out): 32 of them,
     not the audit's 8 — engine/kernels/server carried 8, bench-gpu
     (a workspace member) 2 more, and the 7 standalone cargo-oxide
     tool crates 22 — all flipped to the tag in the same round.
   Both coexist: oxide kernels auto-loaded from PTX when present, cuTile
   fallback. A third path: hand-written **sm_120a PTX** modules for Blackwell
   (dp4a/mma.sync/cp.async mbar kernels, stream-K batch GEMM).

3. **Verification-first architecture — proof load is risk-tiered (2026-12-23):
   the full battery only where proofs pay.** New code ships with the
   verification its risk class requires (tiers defined in "Formal
   Verification"); deferred proofs go to the tracked debt backlog
   (docs/status/verification-debt.md) — tracked deliverables, never silent
   skips.
   - **Kani** proves safety (no panics, no OOB) on Rust code — bounded instances
   - **Verus** proves properties for ALL inputs (deductive, unbounded) via SMT
   - **TLA+** model-checks state machines (scheduler, speculative decoding)
   - **Property tests** cover f32/f64 properties Kani/Verus can't handle
   - **DualPipeline** validates numerical equivalence between implementations
   - **Shared trait contracts** (`Verified*` in kernel-api) bind real impls
     to Verus specs — `debug_assert!(well_formed())` in mutating methods
   - **Inline `verus!{}` blocks** in engine source — compiled to nothing by
     normal `cargo build` (vstd ghost erasure), canonical proofs in
     `verus-verified/`
   - **Drift detection** in `run-verus.sh` — compares struct fields and
     function names between source and Verus re-declarations
   - **Cross-validation** against llama.cpp itself via C-generated vectors
     (`tests-ggml/`)
   - **Lean 4 (`#[verify]`, cuda-oxide preview)** proves Rust-level OXIDE
     kernels at compile time — `no_oob_idx`, `disjoint_writes`,
     `no_data_race`, `uniform_barriers` — and erases the proven bounds
     checks before PTX lowering (first verified kernel: `quantize_q8_1`,
     2026-11-28; recipe + boundary report in kernels/AGENTS.md and
     docs/status). Hand-written PTX kernels and raw-pointer oxide kernels
     remain trusted-infrastructure/beyond the grammar today.
   - cuda-oxide's PTX codegen and NVIDIA hardware are trusted infrastructure
     (like rustc/CPU); the Lean verification sits INSIDE the cuda-oxide
     build, so its TCB adds only the lean-exporter + Lean kernel.

4. **Inference traces are first-class.** Every forward pass produces a
   structured `InferenceTrace` at configurable granularity. The API exposes
   traces as queryable, diffable, replayable objects — not debug artifacts.
   `tools/trace-cli` is a TUI viewer/differ/exporter for them.

5. **Deterministic by design.** Seeded RNG for sampling, controlled reduction
   order in kernels. Same input + seed = bit-identical output. On GPU,
   cuda-oxide's Rust-level control enables deterministic reduction without
   post-hoc hacks. DETERMINISM IS CONCURRENT TOO: the contract holds under
   co-resident GPU load, not just on a quiet box. Hand-written PTX cross-warp
   shared-memory exchanges MUST use bar.sync rendezvous — the lock-free
   arrive/poll handoff (membar.cta + red.release counter / ld.acquire poll,
   however spec-correct) is BANNED on this hw/ptxas lineage: three incidents
   (2026-10-29 mbarrier + plain-arrive forms, the 2026-12-11 "prefill
   ignition" release/acquire form — racecheck-nameable, rare
   scheduling-dependent stale reads that made the qwen4 GPU ppl arm a random
   variable; see docs/status 2026-12-11 + kernels/AGENTS.md).

6. **Ternary models are both a verification showcase and a deployment
   target.** Ternary weight ops ({-1,0,1} → add/sub/skip) are fully decidable
   by Kani — no floating-point approximation in the weight path. The bit-packing
   roundtrip is a textbook formal verification target. Formats: TQ2_0
   (GPU-friendly 2-bit), TQ1_0 (CPU, base-3 SIMD-unfriendly), I2S/TL2
   (bitnet.cpp LUT formats), PrismML Q2_0/Q1_0 (see below).

7. **The llama.cpp translation is the reference, not the product.** `ggml/`
   mirrors upstream file-by-file (doc comments cite C line numbers) so
   behavior can be diffed against upstream and cross-validated with
   C-generated vectors. Optimized paths then diverge deliberately (staticpar
   pool, persistent-thread BitNet decode, fused kernels) with DualPipeline
   proofs covering the divergence.

## NemoChonk support (Mistral 5 Nano)

GGUF arch `nemochonk` (NemoChonk-Nano-95B-A7B-Preview, issue #50): the
CPU reference forward (`engine/src/nemochonk.rs`, llama.cpp
nemochonk.cpp @ e87e6459 op-for-op — the rung-1 record) + the composed
GPU bridge (`engine/src/nemochonk_gpu.rs`). The three mechanisms beyond
the qwen4 machinery: **Householder GDP** (r=3 gated-delta-rule steps
per token, decay-on-first/read-on-last, the [24,128,128] transposed
state), the **latent shortcut MoE** (sigmoid routing in SCORE space,
experts act in the 768-dim LATENT — `lat`, never the routed stream),
and **NoPE sparse MQA** + the DSA lightning indexer (top-2048 cells,
dense below). 40 blocks: 32 GDP + 8 sparse-MQA mixers, ≤1 FFN-family
sublayer each. **The GDP sublayer runs on GPU at decode** (rung 3
rung 1): the concat q|k|v|z|beta|alpha projection (ONE Q6K-requant
GEMV — the qwen4 stage-1 double-quantization precedent) + the o_proj
ride the kpar8_db Q6K kernels (203 GB/s measured on the GB10 — the
DSL tile path ceilinged at 45 GB/s, see docs/status 2026-12-30e);
conv1d/norms/the r-step recurrence ride the `cutile_deltanet` DSL
kernels; the state is device-resident across decode steps (the
(ptr, generation)-keyed epoch syncs around CPU prefills — single-
session v1). TEMPURA_NO_GDP_GPU bisects; the m-gate
TEMPURA_NEMO_GDP_MAX_M (default 1) keeps prefill on the CPU path.
The MoE experts: the GGUF's own MXFP4 bytes, host-registered
(DEVICEMAP) — r2's scalar/mma tiers; since rung 3 rung 2 the mma
tier routes the FAT-TILE kernel (`mxfp4_mma_grouped_fat`, BN=128
n-columns/program at the recorded shapes, 9-13 → 95-112 GB/s cold;
the 8-wide kernel is the TEMPURA_NO_MMA_FAT bisect; bn=16 is
bit-neutral, bn>=32 is the backend's wide-tiling class — band-gated
2-3 ulp x abs_acc in the probe's fail-closed fat_gate) + the wide
clamp ([128]-tiles, TEMPURA_NO_WIDE_CLAMP) + the fat quantizer (TB
blocks/program via the grid_hint dummy arg, TEMPURA_NO_FAT_QUANT /
TEMPURA_NEMO_QUANT_TB) — both bit-identical to their [1]/[16]
predecessors (engine-level nll+bits EXACTLY equal). Since rung 4 the
trunk projections ride the same Q6K-requant + kpar8_db language
per-class (lm_head / the MoE host / the MQA projections / the dense
FFN; per-class TEMPURA_NO_* bisects, m==1 gates keep prefill on the
CPU forward). Since rung 5 the MQA DECODE ATTENTION rides the
flash-decoding pair over a per-session device K/V mirror
(`cutile_nemo_attn`, the Qwen4SessionQsa pattern; the kernel is the
DENSE-WINDOW class — it runs only while n_kv <= top_k, where the
mask-free row is exact; engaged rows carry the (causal ∩ top-k)
INTERSECTION mask per the model's own reference — the rung-5
union-vs-intersection divergence RESOLVED 2026-12-31, the rung-1
union mask was wrong — and stay on the CPU masked reference, the
kernel's top-k gather extension the recorded follow-up;
TEMPURA_NO_MQA_ATTN_GPU, online-softmax band ~4e-7
rel-of-abs_acc CPU-anchored) and the bridge's quantizers are
ROW-SELECTIVE — only the r valid rows of the g16 padding are walked,
the clamp fused inline (`relu_clamp_sq_quantize_rows_sel`;
TEMPURA_NO_ROWSEL_QUANT; bit-identical for the valid rows, stale
always-finite pad bytes never read past the gather).

## PrismML Bonsai support

PrismML (https://prismml.com) publishes Bonsai ternary models — 27B-class
multimodal models at 1.76 effective bits/weight (~5.9GB), ternary {-1,0,+1}
weights with FP16 group-wise scaling (Bonsai 2 27B, Sept 2026, based on
Qwen3.8 27B, Apache-2.0). Bonsai runs on phones/laptops where **KV cache is
the memory bottleneck** — this motivated the hybrid DeltaNet work.

tempura supports the Bonsai 2 GGUF format (VALIDATED 2026-11-28 on
Ternary-Bonsai-2-4B/27B, ppl-gated vs llama.cpp, see docs/status):
  - `Q2_0 = 42` — the UPSTREAM ggml Q2_0 (PrismML-upstreamed): QK=64,
    18 bytes/block (f16 scale + 16 packed bytes), codes 00=-1/01=0/
    10=+1/11=+2, value=(code-1)*d. The OLD gen-1 PrismML layout
    (QK=128, 34 B) is dropped — current llama.cpp cannot load gen-1
    files either. **NOTE: upstream GGUF uses 39 for MXFP4; we use 39
    for bitnet.cpp I2S. Do not "fix" these ids without checking loader
    + producers.**
  - `Q1_0 = 41` — companion 1-bit format (not used by Bonsai 2).
  - CPU vec-dot in the ggml registry (`vec_dot_q2_0_q8_0` — two Q8_0
    blocks per Q2_0 block, unit-gated) + typed mmap path. GPU Q2 paths
    (`cutile_quantized_gemm.rs`, `oxide_q2_gemv_host.rs`) RETARGETED to
    the upstream layout (2026-11-30, branch q2-gpu): 5-u32-per-block GPU
    format (f32 scale + the 16 raw qs bytes as LE u32 words — element e
    is bit-pair e%16 of word e/16, so packing is a byte-copy); decode
    GEMV (oxide `q2_0_gemv_decode`, smem-staged x, >48 KB staging
    opted in via cuFuncSetAttribute) + prefill rows kernel
    (`q2_0_gemv_rows`: row loop inside the program, x from global with a
    row-stride param, per-row BIT-IDENTICAL to the decode kernel);
    maybe_upload_q2 re-enabled (bytes from the TYPED registry — get_q2
    stays empty for upstream files; TEMPURA_NO_Q2_GPU=1 bisects);
    forward_hybrid's FFN + lm_head route through gemm_any_d2d_slot so
    the packed weights dispatch; hd_prepare's signs-key lookup gained
    the Q2 arm. VALIDATED on Bonsai 2 4B (GPU ppl 14.4465 vs llama
    14.4448-class = 0.9999x, 32 chunks, 0 NaN) and **27B on GPU**
    (ppl 10.2715 vs llama.cpp 10.2709 = 1.0001x in-bench, 16 chunks,
    0 NaN, ~11 GB VRAM on 32 GB, 1044 s/16 chunks with the GPU GDN) —
    see docs/status 2026-11-30e. The GPU-GDN sublayer's projections
    route through the same chain (upload_gdn -> try_upload_proj_std;
    the m=1 gemms through gemm_any_d2d_slot). The m>=2 ragged batch graphs / CUDA
    decode graphs for Q2 (serving path) remain open work (hybrid
    serving is v1 single-session eager anyway).
  - **prism.hadamard activation runtime** (`engine/src/hadamard.rs`):
    Bonsai 2 stores every large weight in a blockwise-rotated basis
    (W_f = W·D·H, block 512/1024 Sylvester-Walsh Hadamard + explicit
    ±1 signs per input width). tempura applies signs-then-H to the
    activation before every folded matmul, H-then-signs after the
    latent token_embd lookup, and the GDN v-head tiled→grouped
    permutation for ssm_out. llama.cpp b11556+ semantics.

The hybrid attention+DeltaNet pipeline (Qwen3.6-style: in_proj → conv1d →
SiLU → L2-norm → beta/alpha → recurrence → ssm_norm → z-gating → out_proj)
**is validated against real Qwen3.5-0.8B (ppl 1.0001x llama.cpp) and
Bonsai 2 4B (0.9996x) weights** — 2026-11-28, after fixing five bugs incl.
the GDN GQA ROUND-ROBIN head mapping (ggml `iq1 = iv1 % neq1`, NOT block)
and a bench-perplexity BOS-substitution eval bug (the first 4B reading of
0.925x was that eval bug, not model error — see docs/status 2026-11-28).
Final gates: 0.8B 1.0001x, 4B 0.9996x, Bonsai 2 27B 1.0005x, Qwen3.8-27B
1.0030x.
Qwen3.8-27B = same qwen35 arch (16×[3×(GDN→FFN)+1×(GatedAttn→FFN)],
IMROPE = split-half over the first 64 of 256 head dims, QK-norm,
fused Q+sigmoid-gate projection).

**GPU support (branches gdn-gpu + gdn-kernel + hybrid-resident, VALIDATED
2026-12-01)**: `forward_hybrid` is FULLY device-resident (the residual
stream never crosses; the FFN down_proj D2H and GDN round-trips are
GONE) AND the qwen35 attention sublayers run on GPU
(`attn_sublayer_gpu`: fused Q+sigmoid-gate split kernel with the q bias
folded in, per-head QK-norm, IMROPE partial rope over 64-of-256 dims
(cutile_rope_interleaved_partial), wrapper-level paged KV, sigmoid
gating; TEMPURA_NO_ATTN_GPU=1 bisects to the host bridge in
engine/src/deltanet_host.rs). GDN sublayers on GPU since gdn-kernel
(kernels/src/cutile_deltanet.rs — ROW-PARALLEL recurrence,
probe-gated; TEMPURA_NO_GDN_GPU=1 bisects). With main's q2-gpu merge,
the hybrid GDN/FFN/lm_head projections ride the PACKED Q2 kernels
(gemm_any_d2d_slot: m=1 oxide GEMV, m>1 rows kernel) — the f32-dequant
route is the TEMPURA_NO_Q2_GPU=1 bisect. GATES: Bonsai 2 4B 32-chunk
ppl **14.4461 vs llama.cpp CUDA 14.4448 = 1.00009x**, 0 NaN,
bit-identical to the f32 path; **27B 16-chunk 10.2719 = 1.0001x**
(attention on GPU, ~20.6 GB on 32 GB); 8-chunk process time
486.0 -> 341.5 s (-30%) across the round; coherent greedy server
smoke. v1 scope: single-session, no batch/spec paths (guarded with
asserts); the m=1 DECODE STEP runs through a CUDA GRAPH since the
hybrid-graph round (2026-12-02f, branch hybrid-graph):
`forward_hybrid_decode_graph` captures the full body after 3 warm-up
steps (device-read kv_len/write-offset/rope-table-content, conv-history
SNAPSHOT pattern, two-cell residual rotation, LIFO GDN buffer pool,
name-keyed GEMV pools, parked hd views); BIT-IDENTICAL to eager (nll
EXACTLY equal both arms, 4B 14.4461 / 27B 10.2719 = 1.0001x llama, 0
NaN), server tg256 4B 32.9->40.5 (+23%) / 27B 9.7->10.9 tok/s (+12%),
TEMPURA_NO_HYBRID_GRAPH=1 bisects; the engine's m=1 batch decode tick
routes through forward_hybrid (hybrid_batch_step) so GPU hybrid serving
works again (the p24 multi-session engine hit the v1 batch assert on
main); m>1 hybrid ticks still assert (concurrent hybrid clients
unsupported); CLOSED 2026-12-08 (branch warmup):
`CutileGpuModel::warmup_family_forwards` pre-compiles the
hybrid/qwen4/MLA/gemma-4 kernel specializations at load time (real
dummy forwards on a throwaway session; hybrid warms the GDN
next_pow2(m) ladder 2..512 + the decode graph) and
`CutileMatMul::with_device` enables cutile's persistent on-disk cubin
cache (~/.cache/cutile/kernels) — bisects TEMPURA_NO_JIT_WARMUP /
TEMPURA_NO_CUTILE_DISK_CACHE; the 4B's lm_head is TIED (f32) while the
27B's is a real Q2_0 output.weight — both route gemm_any_d2d_slot (a
gemm_d2d call there silently zeroes packed weights; fixed twice, see
the status entry). NOTE: forward_hybrid advances the session KV counter
itself and resets the wrapper-level GPU KV + GDN device state ONCE PER
FORWARD at position==0 (a per-layer reset wiped earlier layers' conv
rolls — the gdn-kernel round's bug). The branch also carries the fix
for the tied-lm_head fold shadowing (the MLA merge broke every Bonsai
CPU ppl, 16.70 -> 665904; fixed + validated 1.00003 vs llama CUDA).

## The commit gate

The tool-gating ruling (org practice 22, org@e8b7581): the
fmt/actionlint/zola set gates COMMITS via the tracked `.githooks/`
directory — the gate set mirrors this repo's CI set, never invented,
never weakened. CI has no lint arms (deny.yml is the supply-chain
gate, never a commit gate; kani.yml is CI/fishtank-class under the
laptop Kani ban; tlc.yml is TLA+; pages.yml is the site build), so
this gate IS tempura's first fmt-class enforcement. Setup once per
clone:

    git config core.hooksPath .githooks

`.githooks/pre-commit`, everything under the `rust-toolchain.toml`
pin (plain-PATH cargo is the host's ambient build and ignores the
pin):

- `cargo fmt -p <the 14 workspace members> -- --check` — always,
  sub-second. SCOPED `-p`, NEVER `--all`: cargo fmt --all also walks
  local path-based deps (the dashi lesson); this repo's git-dep
  conversion already removed the cross-repo path deps, so the two
  enumerate identical sets today — `-p` is the invariant against a
  future path-dep reintroduction. Staged `*.rs` additionally gets a
  direct `rustfmt --check` (edition per owning manifest) — the
  standalone oxide tool crates, `scripts/`, and `verus-verified/`
  are invisible to cargo fmt. A machine-local pre-commit under
  `.git/hooks/` (the RH leaktk scanner on corp hosts) is chained to
  first — core.hooksPath replaces the hooks dir, never a local check.
- actionlint — when `.github/workflows/*.yml` is staged.
- `zola build` in `docs/` (pages.yml's Build site step; the adidoks
  submodule) — when `docs/**` is staged.

clippy — TOUCHED-CRATE-SCOPED per commit: `cargo clippy -p <crate>
--all-targets -- -D warnings`, one `-p` per staged `.rs` file's crate
(full-workspace is too heavy for per-commit use), DEFAULT features.
The org#10 debt round (2027-01-02) cleared the 1,051-finding census
per-class first — the three deny-by-default correctness sites
root-caused (two recorded allows: erasing_op's structured-offset
idiom, the verbatim vec.h SQRT_2_INV; one real fix: repack_llama2's
pub-unsafe-fn contract) — then wired this arm; a guaranteed-red gate
is never landed. The clippy SUBCOMMAND resolves cargo-clippy via
PATH: the hook PREPENDS the pinned toolchain's bin dir (this
laptop's /usr/bin cargo-clippy is Fedora 1.100 and would lint a
different baseline — the org #9 shadow; fmt is immune, its binary is
resolved directly). tempura-bench-gpu (cutile default = the CUDA
toolkit) and the cuda/cutile/npu-intel/nixl opt-in arms lint on
their own hosts, never this hook's laptop surface; the
default-features run is x86-only (kernels' NEON arms are GB10-class).

What stays CI-class or battery-class: cargo-deny (supply-chain),
Kani (CI shards / fishtank — NEVER the laptop, the absolute ban),
TLC, and the GPU batteries (ppl / bench-fingerprint / sanitizer
gates — fishtank). `--no-verify` is forbidden for agent commits; a
red gate is fixed, never bypassed; a missing tool fails the gate
closed with its install one-liner.

## Conventions

- All commits must be signed off (`git commit -s`)
- **KANI IS DIFF-SCOPED (standing policy, EP round 29):** every round's
  battery runs the Kani harnesses covering the code THE ROUND MODIFIED;
  unrelated harnesses live in the CI shard (memory cap, never blocking a
  round they're irrelevant to). GRANULARITY IS A DESIGN OBLIGATION:
  harnesses split into per-property sub-harnesses sized so a
  modification maps to a small cheap set (round-9 sizing: concrete dims,
  pure integer, seconds, VERIFIED). The round gates are the bit-exact
  order-faithful references, the exhaustive units, Verus (unbounded
  pure-integer), and the real-transport gates.
- **Push to the branch EVERY COHERENT STEP (the restart-survival rule);
  and NEVER respond to an editing mistake with a rewrite** — an
  editing artifact (duplicated hunks, mangled blocks) is fixed by
  REVERTING the bad edit (`git checkout <last-good> -- <file>` or
  `git revert`) and re-applying the minimal change surgically; the
  repo's history IS the state machine. Whole-file/module rewrites after
  an editing slip destroy the review surface and are a standing
  violation (EP round 29, user correction 2026-12-10).
- Rust edition 2021, resolver v2 (standalone oxide tool crates may use 2024)
- No comments unless the WHY is non-obvious
- Tests go in `#[cfg(test)] mod tests` at bottom of each file
- Feature flags:
  - kernels: `cpu` (default), `cuda` (alias of `cutile`), `cutile`,
    `oxide-gemv`, `openmp`
  - engine: `cuda`, `cutile`, `oxide-gemv`, `edge-metrics`, `openmp`,
    `nixl` (network KV transfer via the `nixl-sys` git dep from the
    tp-ring crate repo — the vendored seam's one home, pinned to
    ai-dynamo/nixl v1.5.2 (e72c52c7) since 2026-12-07, round 17 — needs a
    local NIXL+UCX install; no-root build recipe in docs/status 2026-12-04),
    `nixl-vram` (= nixl + cuda-core: VRAM staging/arrival arenas),
    `npu-intel` (the zeolite git dep @ rev 2f9729e — `ZeoliteBlobModel`
    implements InferenceModel over a compiled genai blob on the Lunar Lake
    NPU; the ppl gate's --device npu arm, #26; `tempura serve --device
    npu` through the same seam since #52 — the blob's weights ride
    `TEMPURA_NPU_BLOB`, the GGUF stays the tokenizer/config source)
  - server (lib): `cuda`, `cutile`, `otlp`, `openmp`, `nixl` (PD
    coordinator mode — enables tempura-engine/nixl), `nixl-vram`
    (--pd-vram-arena: the decode role's arrival arena in GPU memory),
    `npu-intel` (--device npu serving, #52 — enables
    tempura-engine/npu-intel)
  - cli: same seven, forwarded to tempura-server (the `tempura` binary
    lives here — `cargo build -p tempura --features otlp` etc.)
- NEVER RUN MULTIPLE INSTANCES AT THE SAME TIME. CHECK AVAILABLE MEMORY.
- Update this file when adding crates/modules/capabilities — CLAUDE.md is a
  symlink to it, so one edit covers both.

## Implemented capabilities

**Models & loading**
- [x] GGUF v3 (all ggml quant types incl. IQ2*/IQ3*/IQ4*, TQ1_0/TQ2_0, I2S,
      upstream Q2_0 (Bonsai 2) + prism.hadamard folded-weight runtime,
      BF16; mmap zero-copy I2S/F16 access);
      2026-12-31 (branch nemochonk-tp-a, #50 R7a): SPLIT GGUF SHARDS
      mmap-streamed as ONE contiguous virtual mapping on the quantized
      path (`from_file_quantized` -> `VirtualConcat`: PROT_NONE
      reservation + MAP_FIXED per shard, page-aligned slots, global
      offsets, arch threaded from shard 1 into the continuation parses
      -- the ggml-org split writes general.architecture ONLY into
      shard 1; without the hint the type-39 per-arch resolution
      silently falls to the llama table). The 217.33-GiB
      NemoChonk-Flash class loads with zero RAM copies;
      `from_path_quantized`'s std::fs::read merge stays the RAM
      fallback (the OOM class at this size -- ep_gate's shard loads,
      unchanged);
      2026-11-28 (longtail): the loader's private legacy-quant
      dequants (Q4_0/Q4_1/Q5_0/Q5_1) FIXED to ggml's split-half
      nibble layout (were sequential 2j/2j+1 -- silent per-block
      weight permutation on every legacy-quant tensor; found via
      gemma-3-1b's Q5_0 mix, pinned bit-exact to the kernels
      reference by test);
      2026-12-10 (engine TQ alignment): TQ1_0 (id 34) / TQ2_0 (id 35)
      are FIRST-CLASS ggml types end to end -- typed mmap + f32 routes
      decode through the C-vector-gated ggml registry (mul_mat_q) +
      the corrected kernels dequant; the old-geometry quantized.rs
      island + kernel-api's MatMulQ::forward_b_transposed_tq2 are
      DELETED (one decode implementation); bitnet.cpp I2S/TL1 bytes
      ride the typed map under a NEW tempura-internal
      kernels GgmlType::I2S transport tag (previously aliased ONTO
      TQ1_0 -- one tag, two layouts); id-34 bytes are base-3 and the
      byte-count fix (54 B/block) landed in tensor_data_size;
      engine gate: gguf_loader::tq_gate_tests (crafted-GGUF both
      routes + encoder pin bit-exact vs the tests-ggml C vectors)
- [x] Safetensors (F32/BF16→MXFP4 tiling), HF config.json auto-detection
- [x] Marlin-class native W4A16 kernels (#57 rung 2b, `kernels/marlin/`):
      the vendored vLLM v0.36.0 device tree compiled to committed
      sm_120a/sm_121a cubins (byte-identical outputs to vLLM's own wheel,
      pinned by engine/tests/marlin-fixtures); the Rust staging
      (engine/src/marlin_staging.rs -- golden-pinned, 4 Kani harnesses)
      + dispatch (kernels/src/marlin_dispatch.rs -- the marlin_mm port)
      serve GPTQ/AWQ int4 end-to-end (ppl 15.5565 vs vLLM 15.5358 ->
      1.00133; MMLU 94.8%; TEMPURA_NO_W4A16_MARLIN=1 bisects to the
      Q6K-requant arm); the fp4 gemm+staging arms landed (probe-validated)
      with the compressed-tensors loader arm the recorded follow-up; the
      rebuild contract: SASS-identical + output-golden-identical
      (kernels/marlin/build.sh, nvcc required, never run by cargo/CI).
- [x] W4A16 packed safetensors (GPTQ/AWQ, #57 rungs 1+2a):
      `engine/src/w4a16.rs` parses + dequantizes (bit-exact vs llama.cpp
      `dequant_gptq` and vLLM 0.36's `awq_dequantize_triton` -- frozen
      oracle fixtures in engine/tests/w4a16_oracle.rs); the constraint
      matrix enforced fail-closed (bits=4, groups {-1,32,64,128}, AWQ
      gemm only, desc_act rejected, compressed-tensors recognized but
      unwired); serving routes through QuantizedWeights
      (from_safetensors_w4a16_dir; tied lm_head synthesized; CPU quantized
      forward + Qwen2 q/k/v biases) and the GPU upload requants the f32
      projections >256k elems to Q6K (upload_q6k_requant_padded, the
      kpar8/mmq serving class; TEMPURA_NO_W4A16_Q6K=1 bisects to f32);
      ppl-gated vs vLLM as the external oracle (scripts/vllm-ppl.py +
      the ppl-gate `vllm` engine arm; llama.cpp cannot gate this family).
      GPU-forward fixes the class forced: the kpar shared-scratch
      aliasing (per-site slot submits) and apply_qkv_bias's silent skip
      on pooled-clone tensors. Tier-0 Kani shards born split
      (w4a16_*_bounded). The m>=2 ragged-batch path at 0.5B-class dims
      (14 heads/896/q_pad 1024) is broken for GGUF and W4A16 alike
      (routed finding, not this round).
- [x] Tokenizer: HF tokenizer.json, GGUF-metadata extraction, chat templates
      (Jinja2/HF), special-token registration
- [x] 7 architecture families (6 + DeepSeek-MLA), 29+ model_types
      mapped (see config.rs);
      2026-11-28 (branch longtail): Qwen3 dense+MoE (qk_norm, MoE keys,
      real-model ppl-validated on Qwen3-0.6B, CPU/llama ratio 1.0096)
      + Gemma-3 (5:1 sliding/global interleave with per-layer rope base
      + query scale, real-model ppl-validated on gemma-3-1b-it, ratio
      1.0038; f32 prefill path wired, quantized-decode SWA +
      paged-attention window = ~~recorded gaps~~ CLOSED 2026-12-22
      scaffold-r1: the quantized route applies the SWA window at every
      seq — prefill via the R4 twin window path, m=1 decode via
      par_attention_decode(kv_start) contiguous +
      par_attention_decode_paged(kv_start), bit-exact at kv ≤ window
      and llama.cpp-window-semantics at kv > window; the still-open
      window gaps are the f32 PAGED route (forward_paged has no window
      param) and gemma-2's softcap arm) + Llama-4 config-level only (rope pairing/patterns parsed;
      chunked attention + interleaved MoE NOT wired — do not claim
      support); 2026-11-29 (branch gemma4): **Gemma-4 TEXT stack** —
      dedicated forward_gemma4_quantized (per-layer SWA pattern array,
      dual head dims 256/512, KV-shared layers, PLE per-layer
      embeddings, partial NEOX rope on full layers via the rope_freqs
      factors, unweighted per-head V RMSNorm, attn scale 1.0, GeGLU,
      double-wide MLP on KV-shared layers, layer_output_scale, final
      softcap), per-slot KV-cache head dims, gemma4 SPM-style-BPE
      tokenizer, GGUF keys incl. scalar-or-array forms; REAL-MODEL
      VALIDATED on gemma-4-E2B-it Q4_K_M: ppl 123.5597 vs llama.cpp
      123.1802 = 1.0031 PASS, coherent greedy; 2026-11-29b (branch
      g4-gpu): **GPU (cutile) PATH** — dedicated forward_gemma4 in
      cutile_gpu_forward (the same mechanism set on the GPU machinery:
      windowed paged flash attention, pair-frozen rope, per-head
      block-rmsnorms, a uniform max-head-dim KV pool with zero-padded
      SWA rows, KV-slot indirection, PLE on device; eager, decode
      included, batch falls back to per-row), REAL-MODEL VALIDATED:
      GPU ppl 124.2370 vs llama.cpp CUDA 123.1802 = 1.0086 PASS,
      coherent greedy through the server; the m=1 CUDA graph / oxide
      decode-attn / ragged batch fast paths, f16/e4m3 KV pools (window
      kernel is f32-only), and non-pow2-h prefill perf = recorded
      gaps; MoE (26B-A4B), 12B Unified input path, vision/audio, MTP
      drafters remain gaps — do not claim them
- [x] Hybrid Attention/DeltaNet layers (gated delta rule, recurrent +
      chunked; VALIDATED on real qwen35-family weights: Qwen3.5-0.8B ppl
      1.0017x llama.cpp, Bonsai 2 4B 0.925x, chunked≡recurrent ≤1.4e-4)
- [x] Qwen4 (qwen4exp arch: Qwen4-35B-A3B, Qwen3.8-Flash-Next) CPU
      forward -- engine/src/qwen4.rs: hc=4 hyper-connection residual
      streams (two low-rank mixers/layer + head mixer replace every
      norm), QSA sparse attention (MQA indexer over pools of 4 cells,
      top-512-pools+tail selection, dense GQA over the selected cells),
      sigmoid-z GDN, softmax-topk MoE with sigmoid-gated shared expert
      on every layer, PLE n-gram hash embedding (16 rows/token from the
      mmap-only IQ4NL table, EOS-cut windows, gated residual + dilated
      depthwise conv), IMROPE with rope.dimension_sections. MTP block
      and vision NOT loaded (v1). VALIDATED vs llama.cpp a4e5552 on
      unsloth UD-Q4_K_M (2026-12-04, see docs/status): stage ladder
      exact, 32-token logit corr 0.99+, ppl gate see docs/status.
      PD-TRANSFERRED (2026-12-08, branch pd-qwen4): qwen4 sessions
      cross the PD coordinator's wire with their QSA/GDN/PLE state
      (see the PD COORDINATOR note above) — bit-exact vs monolithic
      on tiny-config AND the 35B (all four pd_eval arms). Also
      FIXED: the tempura-kernels Q5_K vec_dot qh layout bug (inflated
      every Q5K dot since translation; found by the ladder) and the
      loader now keeps all registry-covered quant types mmap-typed
      (Q8_0/Q5K/Q2K/Q3K/IQ*) instead of dequanting to f32. CHAT
      INTEGRATION (2026-12-07, branch qwen4-chat2, see docs/status):
      the GGUF ships no tokenizer.chat_template — the HF
      tokenizer-compat chat template (engine/src/templates/qwen4.jinja)
      is the arch-keyed fallback, byte-exact vs the transformers
      apply_chat_template oracle (golden test); the server streams
      reasoning as reasoning_content (think-block filter, both SSE and
      non-stream), renders+parses Qwen4-format tool calls
      (Qwen4Parser), and accepts enable_thinking / reasoning_effort
      passthrough; server smokes on the 35B GPU forward coherent and
      raw-prompt-baseline-identical
  - 2026-12-04e (branch qwen4-gpu): **GPU STAGE 1** — every projection
      GEMM on the device through the `CutileGpuModel::qwen4_gpu_qmm`
      HOST BRIDGE (upload -> gemm_any_d2d_slot -> download; Q4Exec in
      qwen4.rs threads it through the whole CPU forward with per-weight
      fallback), everything non-GEMM on the CPU reference. Weight
      upload branch in from_quantized: 31234 projection tensors, Q4K
      RAW when the sm120 oxide kernels demand it (uses_raw_gguf — the
      42-u32 packed layout was misparsed garbage, found via the TD
      ladder), Q6K requant with zero-padded K for the no-kernel dtypes
      (Q5K/IQ4XS/Q8_0/BF16 — 0.6% ppl cost at 32 chunks), f32 for
      <=64k-elem tensors; the IQ4_NL PLE table stays host-mmap.
      TEMPURA_NO_Q4_GPU=1 bisects. VALIDATED: tiny-config GPU-vs-CPU
      logits 5.7e-7/7.9e-7; 35B 32-chunk GPU ppl 6.1607 = 1.0182x
      llama.cpp CUDA (gate 1.10), 0 NaN, 58.6 s/chunk = 3.8x CPU;
      coherent greedy server smoke. v1 single-session eager (no batch/
      graphs); stage-2 device-residual + QSA/HC/PLE kernels + decode
      perf (~2 tok/s) recorded as follow-ups (docs/status 2026-12-04e)
- 2026-12-08c (branch qwen4-prefill): **PREFILL RESIDENT — the two
    recorded un-reached items CLOSED** (the m>1 MoE device story +
    resident prefill): four bisected m>1 device arms in
    forward_qwen4_exec — the GDN sublayer (q4_gdn_prefill_gpu: the
    m-generic decode kernels at m>1, per-session device state, the
    stale-flag direction flip), the QSA attention loop
    (q4_qsa_prefill_gpu: per-token scores/topk/gather over one upload
    set, session-pool delta uploads), the HC mixers
    (q4_hc_mix_prefill_gpu + the q4_hc_split_silu m>1 split kernel +
    q4_gemm_dev_d2d), and the COMPLETE MoE sublayer
    (q4_moe_prefill_full_gpu: one input crossing, device row-pad
    staging, shared expert d2d + shared_add fold — item (d); the m>1
    token combine itself was already device-side since 12-05d).
    TEMPURA_NO_Q4_{GDN,QSA,HC,MOE_PF_FULL}_PREFILL=1 bisect each;
    TEMPURA_Q4_PP_PROF=1 is the stage ladder. MEASURED on the 35B:
    bench pp128 88.9 -> 317 / pp512 129.4 -> 601 tok/s; REAL
    (/tokenize-calibrated — the bench prompt under-tokenizes ~4x,
    every recorded qwen4 pp number is in inflated "bench units")
    523-token prefill 14.0 -> 2.6s. Decode (the m=1 graph) untouched.
    Gates: 4 new arm tests + the qwen4 battery 24/24; ppl 4x8-chunk
    6.1566 = 1.0207x llama (PASS 1.10; honestly above the 1.0145-1.018
    class — the recurrence-form prefill class; the 32-chunk
    single-process arm OOMs at chunk ~21, the known VRAM retention
    issue). Open: stage-5 full residency (res_hc on device), the
    batched QSA kernels, ppl-gate VRAM mode. See docs/status
    2026-12-08c.
  - 2026-12-10f (branch q4ppl): **THE ppl DRIFT ROOT-CAUSED — there
    is NO monotone drift.** The recorded ratio climb 1.0145x → 1.0207x
    → 1.0236x → 1.0256x = ONE real class shift (the 08c
    device-resident prefill arms, ~+0.25% nll — no_all_pf reproduces
    the 12-07 6.1430 and no_res the 12-05d 6.1553 EXACTLY; the
    resident-decode + device-prefill classes are the ladder's real
    movers, strongly overlapping through shared state carriers) plus a
    NOISY GPU measurement recorded one draw per round: per-run
    PREFILL-IGNITION events (rare chunk-sessions whose m=257 prefill
    logits differ by Δlp ~0.1 at one token and poison that session's
    whole state; ±5-10 nll spread) and day-to-day central shifts of
    the SAME tree (the qwen4oom tree: nll 14854.25 twice-exactly on
    12-09, 14866-14873 today; the qsa0fix-era tree now measures BELOW
    it — the recorded +15.9 "drift" between those rounds does not
    exist as a code effect). CPU anchor EXACT: tempura/cpu and the
    NO_Q4_GPU fallback both nll 14783.4942 = the standing 6.1209 —
    the drift was never CPU-side. The ppl gate is ~99.6% m=1 DECODE
    (eval.rs: 254 decode steps per 511-token chunk) — "near-tie token
    flip" attributions were incoherent for a teacher-forced gate.
    Until the ignition nondeterminism is fixed (the recorded
    follow-up; repro + hunt scripts in scripts/q4ppl/), record the
    qwen4 cuda ppl arm as N>=3-run mean ± spread, never single-draw.
    See docs/status 2026-12-10f.
- 2026-12-05 (branch qwen4-gpu2, stage-2 round 1): the bridge
  slot-drain fix (capacity-aware reuse + dtype-filtered drain + the
  preallocated SLOT_Q4_BRIDGE; 98.7k -> 941 synced allocs per 2-chunk
  run, TEMPURA_Q4_BRIDGE_DRAIN=1 bisects) + the GROUND-TRUTH
  diagnosis: TEMPURA_Q4_GEMM_STATS counters prove ZERO device-map
  misses with ~390k bridged GEMMs per chunk (~1523 per decode step,
  MoE experts bridged individually); nsys shows GPU ~1% busy -- the
  walls are per-crossing host overhead (~74us/GEMM), NOT kernels.
  Decode: 2.1 tok/s server / 8.8 tok/s eval-class; prefill 58.1
  s/chunk. 32-chunk gate HELD: ppl 6.1440 = 1.0186x llama CUDA, 0
  NaN. Next-round priority (docs/status 2026-12-05): grouped MoE
  decode via the mla-fast3 blob machinery first (~2x decode), then
  the device-resident forward.
 - 2026-12-05b (branch qwen4-gpu3, stage-2 round 2): **GROUPED MoE
   DECODE LANDED** -- `qwen4_moe_grouped`: per-layer contiguous expert
   blobs (moe_blob.{gate,up,down}) + borrow_raw_parts views replacing
   the per-expert uploads, ONE grouped kpar8 GEMV per projection over
   the selected experts, router GEMM kept on device, moe_route device
   routing (softmax-topk-renorm = the qwen4 semantics), on-device
   SiLU, host combine in ascending-expert order. The blob format per
   layer mirrors the per-expert upload EXACTLY -- on the 35B UD file:
   16 layers IQ4_XS->requant-Q6K blobs, 24 layers raw-Q4K blobs
   (get_typed CANNOT see mmap_q4k -- derive shapes from the raw byte
   maps). Measured: crossings ~390k -> ~130k/chunk (-67%), eval
   decode 113 -> ~57-68 ms/step (1.7-2x), 2-chunk wall 114.1 -> 85.6 s,
   32-chunk gate PASS 6.1237 = 1.0152x llama CUDA (0 NaN, 46.5
   s/chunk under a competing kani load). Numerics class: the per-slot
   GEMV math is bit-identical; the on-device silu (~3.5e-6 rel) shifts
   2-chunk nll 5.0210 -> 4.9984 (a few near-tie token flips).
   Bisects: TEMPURA_NO_Q4_MOE_GROUPED / TEMPURA_NO_Q4_MOE_ROUTE.
   Engine test test_qwen4_gpu_moe_grouped_matches_per_expert (typed
   Q4K experts tiny config): grouped-vs-per-expert 2.98e-7. FOUND: the
   qwen4 SERVER path is CPU-ONLY (no GPU upload; round-1's server
   2.1 tok/s was the CPU forward -- the server wiring is the recorded
   follow-up). See docs/status 2026-12-05b. 2026-12-05c (branch
   qwen4-srv): the qwen4 SERVER path runs the GPU forward —
   decode_step_gpu routes each decode-ready session through
   forward_with_kv (the session carries the QSA/GDN state, so the
   batched kv-slice API cannot carry it; hybrid_batch_step guards
   qwen4 off and forward_batch_decode asserts on hybrid configs).
   Server decode 2.1 -> 9.7 tok/s (4.5x, ITL 104 ms), pp128 1.6x;
   HONEST: pp512 0.5x (bridge-bound per-expert prefill — CPU faster
   at m=512); first request pays cutile JIT warm-up.
   TEMPURA_NO_Q4_GPU=1 bisects. 2-chunk GPU ppl 4.9984 EXACTLY the
   qwen4-gpu3 value (zero engine lines changed); engine cutile
   284/284. See docs/status 2026-12-05c. 2026-12-05d (branch
   qwen4-gpu4): the grouped MoE PREFILL arm (m>1) — the pp512 server
   regression FIXED (22.2 -> 99.2 tok/s = 2.2x CPU; pp128 35.2 ->
   82.6 = 3.8x; one grouped kpar8 GEMV per projection over the
   expert-major slot list, exact host routing, cutile_moe_token_combine;
   class-band gate: grouped-vs-per-expert 4.8e-7). A staticpar
   post-mortem: the first 32-chunk ppl gate launch died to a
   nondeterministic torn-job panic (vec_dot n=14, CPU reference arm)
   + an infinite dispatcher spin on the dead worker's ack; ROOT-CAUSED
   to a staticpar worker double-arrival race (stress-test-proven,
   LATE WORKER-correlated) reading dispatch state the next dispatch
   already overwrote; fixed structurally with the phase-3 re-arrival
   gate (skip a worker's second arrival at a gen it already began)
   + fail-fast on dead workers + run_graph_raw call_mutex. 32-chunk
   ppl gate (third launch, with the re-arrival gate): PASS — CPU 6.1209
   / GPU 6.1553, ratio 1.0056 vs gate 1.10, 0 NaN, 35 s/chunk GPU;
   the CAUSAL fix landed after: the phase-2 wait predicate was
   `==` instead of `<=` — a worker parking between the dispatcher's
   two-step gen publication (gen_atomic, then mutex gen) exited its
   wait with a STALE gen, sent last_gen BACKWARD, and re-arrived at
   already-processed generations (every LATE WORKER message, the
   stress-test double-executions, and the open-gen re-arrivals that
   read overwritten dispatch state = the torn-n crashes). Stress suite
   now runs with ZERO canary/re-arrival messages. See docs/status
   2026-12-05d.
- 2026-12-05e (branch qwen4-gpu5): **STAGE 3, ROUND 1 — THE
  DEVICE-RESIDENT DECODE** (forward_qwen4_res, m=1; the
  hybrid-resident template): the hc residual stream stays on the
  device through the layer loop (cutile_qwen4.rs HC kernels +
  gdn_norm_z_sig, the GDN chain on cutile_deltanet, grouped MoE from
  a device row, shared expert + head mixer + lm_head on device; the
  GDN state is PER-SESSION — Qwen4SessionGdn in the session,
  synced/flushed around host-bridged prefills so multi-client decode
  stays correct). QSA + PLE stay host-bridged (the recorded stage-B
  follow-ups = the remaining decode wall). TEMPURA_NO_Q4_RES=1
  bisects. LOAD-BEARING LESSON: the kpar GEMV routes reuse an
  internal output buffer across calls — any GEMV output retained
  past the next GEMV must be D2D-copied into a path-owned buffer
  (q4_gemm_m1 does this; per-site GEMV slots + exact-n handling for
  the capacity-sized slot buffers). VALIDATED on the 35B: server
  tg64 9.6 -> 17.9 tok/s (1.8x), forward 98 -> 52 ms/tick, coherent
  greedy smoke byte-identical to the legacy arm; tiny-config ladder
  (multi-step decode carry + prefill-after-decode flush) <= 1e-3;
  32-chunk ppl gate see docs/status 2026-12-05e. Prefill unchanged
  (the stage-1 bridge).
- 2026-12-07d (branch qwen4fin): **THE GRAPH UNSEGMENTED — 1 segment**
  (both recorded in-step host breaks replaced by device work, bit-
  identity + ppl gates held; the 12-segment machinery stays as the
  TEMPURA_NO_Q4_SEL_DEV / TEMPURA_NO_Q4_PLE_GPU bisect arms, which
  reproduce the recorded 12-segment nll 1.5992 EXACTLY):
  `qsa_topk_sm120` (kernels/src/qsa_topk_ptx.rs, hand-written sm_120
  PTX, one warp — the EXACT qsa_select_cells oracle: bit-pattern
  score ordering with lower-index tie-break, ascending cell write
  order, -1 padding, device-read n_visible/rank; smem bounds 8192
  pools / 1024 top_pools / kpool<=32, host fallback beyond) +
  `qsa_pool_mean_norm`/`imrope_into`/`pool_scores_cap` (the device
  pooled-key builder: kpool-row mean from a per-session device
  idx_raw pool + RMSNorm + rope at the pool's first-member position
  via a second pre-step-refreshed table; the kernels ALWAYS launch
  with throwaway row bases on non-completing steps — step-stable
  grids; host idx_raw/idx_pooled mirrors move to the end-of-step
  download) + the device PLE sublayer (`q4_ple_gate` +
  `q4_ple_conv_res`: the n-gram hash stays host (pre-step H2D into a
  ple_emb cell), key/value GEMVs + hc_norms + the stream gate +
  dilated conv + residual + a GDN-style ping-pong history with
  pre-step fold-back; TEMPURA_NO_Q4_PLE_GPU=1 bisects). MEASURED
  (35B, A/B vs base under box load): tg64 48.4 -> ~50.5 / tg128
  54.8 -> 57.7 tok/s; per-token decomposition: forward 11.1 ms +
  sample+emit 3.3 ms + ~5 ms tick/SSE/HTTP — the remaining wall is
  SERVER-side (the greedy-argmax on-device route for qwen4 + the
  tick fixed costs are the recorded levers), not graph-side. 32-chunk ppl gate PASS 6.144 = 1.0154x llama,
  0 NaN, AND the SINGLE-PROCESS 32-chunk run is clean (the recorded
  per-process VRAM OOM at chunk 12 does not reproduce on this tree —
  attribution unproven). See docs/status 2026-12-07d.
- 2026-12-07 (branch qwen4fin, round 2): **THE SERVER-SIDE DECODE
  WALL CLOSED — tg64 52 -> 90-93 / tg128 57 -> 90-94 tok/s (1.75x,
  quiet box)**. Two levers: (a) the GREEDY-ARGMAX ON-DEVICE ROUTE for
  qwen4 pure-greedy sessions — the graph replay's lm_head output
  through the Lean-verified greedy-argmax kernel (4-byte download,
  the 3.3 ms host sample+emit + the 152k-float logits row GONE;
  `Q4StepOut{Logits,Token}` threads a greedy flag through
  forward_qwen4_res_graph/q4_graph_replay;
  `forward_qwen4_on_gpu_greedy` with the eager+host-argmax fallback;
  `InferenceModel::forward_with_kv_greedy`; sampled sessions keep
  the logits+top-k-heap path; TEMPURA_NO_Q4_GREEDY_GPU=1 bisects;
  bit-pinned: the tiny-config engine test's greedy token ==
  argmax(eager logits) EXACTLY every step); (b) the "~5 ms
  tick/SSE/HTTP overhead" REFUTED by attribution — client
  inter-arrival p50 is 10.54 ms (engine-faithful; relay ~10 µs,
  engine tick ~0); the mean was a deterministic ~345 ms CAPTURE
  stall at token ~4, ~320 ms of it the fixed pre-capture drain
  sleeps — replaced by cuda-oxide local patch v3's
  `completion::quiesce` (an IN_FLIGHT counter waited to zero
  post-sync; order-independent — the worker's swap_remove breaks
  FIFO), capture now ~25 ms; the v2+v3 diff lived in
  scripts/cuda-oxide-capture-tolerance.patch until org #10 R2
  (2026-12-30) merged it into the fork's tagged main — the git dep
  IS the patch now; no re-applying. ppl gate PASS 6.1428 = 1.0152x llama 0 NaN
  (arms 1/2/4 exactly the recorded values); engine 334/334; smokes
  (chat stream+nonstream, completions, 4 concurrent greedy sessions)
  green. Recorded: the server's near-tie nondeterminism (same-prompt
  flips across requests) is PRE-EXISTING (the pre-change binary
  self-diverges identically — the ppl arms' free-timing class);
  ~92 tok/s is now the 10.6 ms forward wall itself (the next lever
  is graph-side again: the replay's stage-download/host-mirror tail).
  See docs/status 2026-12-07e.
- 2026-12-09 (branch qwen4oom): **THE MULTI-SESSION OOM + RE-CAPTURE
  STORM FIXED** (the 2026-12-08d GuideLLM findings: "c>=2
  unmeasurable, wrapper scratch-pool retention OOM-panics within ~6-8
  sessions; pre-panic ITL 0.4-1.1 s"). TWO root causes, both fixed +
  gated: (1) `deepen_pool` (all three qwen4 LIFO pools, kernels
  cutile_qwen4/cutile_qsa/cutile_deltanet) was ADDITIVE per graph
  capture — ~340 MB/session linear retention, OOM-panic at ~9 sessions
  (the qwen4pp chunk-21 class); now DEPTH-BOUNDED (top up to `extra`
  FREE buffers per size class; a take miss past the target falls back
  to the capture-legal raw cuMemAlloc) — post-fix pools FLAT at
  ~76 MB total from session 2 onward. (2) the shared `rs.block` cell's
  POINTER flipped nearly every multi-session step (put-back-only-if-
  Arc-unwrap-succeeds + the GDN arm stuffing GEMV pool buffers into
  it), invalidating every live decode graph — 42 re-captures per
  6x31 tokens; now the PERMANENT block cell (one [h] Arc for the
  model's lifetime, every producer writes INTO it, no put-backs) —
  0 re-captures, 6x31 concurrent tokens in 4.5 s. GuideLLM qwen4-35B
  sweeps (ctx 4096): c=1 ITL 12.0 ms (36/40 + 4 clean 503), c=2
  35.5 ms (34/40 + 6), c=4 92.1 ms (32/40 + 8 — the livelock round's
  designed clean queueing at prompt-p95 x c > pool; ctx 8192 does NOT
  fit the 35B). Instrumentation kept: TEMPURA_Q4_POOL_STATS=1 (pool
  retentions + live graphs + free VRAM + stale-fp member attribution).
  Recorded follow-ups: ragged-prefill-m class accumulation (bounded,
  ~1 GB per few hundred sessions at c=40), an intermittent lost-request
  shape (one manual-probe hang, unreproduced in the sweeps — engine
  parked in recv with the request in no queue/payload, invisible to
  the stall watch; livelock-round territory). See docs/status
  2026-12-09 (qwen4oom).
- 2026-12-07 (branch qwen4-graph): **THE m=1 DECODE CUDA GRAPH**
  (forward_qwen4_res_graph, the mla-graph template SEGMENTED around
  the in-step host work: the PLE bridge + every QSA layer's top-k
  oracle break the captured region — ~12 segments; everything else
  captured; per-session graphs on InferenceSession.q4_graph, 3-step
  warm-up, pointer-fingerprint validation, bounded capture retries;
  kv appends through kv_scatter_write at DEVICE-READ offsets;
  sentinel-padded FIXED cells counts for the gather; the grouped-MoE
  m=1 combine ON DEVICE (kernels q4_moe_combine, ascending-expert
  order); TEMPURA_NO_Q4_GRAPH bisects). Server tg64 19.2 -> 47.9 /
  tg128 19.0 -> 54.3 tok/s (2.5-2.9x); BIT-IDENTICAL to eager (the
  tiny per-step test + the 35B 2-chunk nll EXACT); 32-chunk ppl gate
  PASS 6.138 = 1.0145x fresh llama 6.0506 (0 NaN, ~11 s/chunk).
  FOUR capture blockers fixed: (a) the cutile LaunchSite holds ONE
  resolution per call site — per-k_pad SITED GEMVs
  (CutileMatMul::gemv_coalesced_into_sited) kill the recompile-per-
  shape thrash (a LATENT hazard for the MLA decode graph too);
  (b) cuda-oxide's retirement thread poisons the context's sticky
  error state when its deferred frees land mid-capture — a LOCAL
  cuda-oxide patch (scripts/cuda-oxide-capture-tolerance.patch,
  pending upstream) makes bind/free retry through the capture
  window. 2026-12-07 (branch crashhunt-capture-race): the SAME
  subsystem held a worse bug — the deferred cuMemFreeAsync racing
  end_capture's teardown SEGFAULTS inside libcuda (the silent
  server crash, root-caused + reproduced standalone; the v1 retry
  made it MORE likely). The patch is now v2: a process-wide capture
  gate serializes begin/end_capture against the retirement frees.
  Reproducer scripts/free-capture-race-repro.rs, upstream writeup
  scripts/cuda-oxide-capture-race-upstream.md — the patches are the
  pinned fork tag now (org #10 R2): building against
  smgglrs-ai/cuda-oxide @ v2026.12-capture IS applying them;
  (c) the f32 m=1 route is the coalesced GEMV into a pooled
  out_buf (the tiled GEMM's zeros+sync_on lock is capture-illegal);
  (d) the stage-B wrong-pool ret class round two (k/q_idx/v drained
  rs.q) + capture-legal raw-cuMemAlloc pool misses + SILU_B-
  divisible shared widths (eligibility). See docs/status
  2026-12-07.
- 2026-12-06 (branch qwen4-gpu6): **GPU STAGE B — the QSA attention
  on device** (kernels/src/cutile_qsa.rs NEW: strided per-head
  QK-norm, table-driven IMROPE (frozen pairs = (1,0) identity), the
  MQA pool-score kernel, the selected-cells gather attention SPLIT
  over cells (flash-decoding + fixed-order combine — the single
  CTA-per-head form measured 3.8ms/layer, the whole decode wall), the
  sigmoid output gate; per-session Qwen4SessionQsa pools mirroring the
  host cache via ONE end-of-step staged download — host stays
  authoritative, prefills need no flush; the pooled indexer keys
  host-computed on the exact oracle; host top-k cell selection;
  TEMPURA_NO_Q4_QSA bisects). Server tg64 17.9 -> 19.2 / tg128 17.5 ->
  19.0 / pp128 80 -> 88 tok/s; forward 51 -> 49.5 ms. THREE
  pool-discipline bugs fixed on the way (the split partials never
  pooled; the QSA GEMV outputs ret'd to the WRONG pool = a ~800MB/
  chunk VRAM leak, OOM at ppl chunk 12; the GDN nz buffer the same
  class). 32-chunk ppl gate PASS as 4x8-chunk processes via the new
  TEMPURA_PPL_OFFSET (GPU 6.131 = 1.0164x llama 6.0318, 0 NaN) — the
  per-process VRAM retention issue (resident+QSA-only, pools clean,
  sessions drop) is the recorded follow-up. THE DECODE WALL IS NOW
  ATTRIBUTED: ~613 stream syncs + ~1600 launches per step (nsys; a
  cutile launch is 2us) — the m=1 decode CUDA graph (mla-graph
  template) is the recorded structural fix. See docs/status
  2026-12-06.
- [x] MLA — Multi-head Latent Attention (DeepSeek-V2-Lite/V2/V3/R1,
      Kimi K2): absorbed CPU path, latent KV cache (1 kv head x
      kv_lora+qk_rope, V = the K-row prefix), deepseek MoE (softmax/
      sigmoid routing, top-k + selection bias, shared experts, leading
      dense layers), YaRN mscale chain, tied lm_head; VALIDATED on
      DeepSeek-V2-Lite Q4_K_M ppl 1.0028x llama.cpp (2026-11-29, fresh
      llama.cpp conversion with the split attn_k_b/attn_v_b tensors --
      old fused attn_kv_b GGUFs are NOT supported, re-convert).
      GPU (cutile) PATH (2026-11-29c, branch mla-gpu, VALIDATED): the
      latent row zero-padded to the pow2 pool width (576→1024; V := K
      duplicate write), per-head k_b absorb / v_b up-projection as small
      GEMMs (k_b f32-dequanted per head, v_b native-RAW-Q4K blob
      slices), MQA paged flash attention at mla_kq_scale, and the
      deepseek MoE with host routing + per-expert gathered GEMMs +
      race-free scatter-accumulate; the Q8_0 expert down-projections
      (k=1408, no GPU format) are re-encoded as Q6K with zero-padded K
      (ceil group scales). GPU-vs-CPU logits unit test at 7.6e-6; ppl
      7.2963 vs llama.cpp CUDA 7.2885 = 1.0011 PASS (8 chunks, 0
      NaN). Eager only (~13 tok/s end-to-end) — decode graphs / oxide
      decode-attn / batch fast paths remain open work.
      2026-12-01b (branch mla-fast, merged with main @ cf822e0, ppl
      HELD 7.2963 on every arm): DEVICE Norm-mode rope
      (cutile_rope_norm, bit-exact vs MlaRope::apply; bisect
      TEMPURA_NO_MLA_DEV_ROPE=1), single-upload MoE routing metadata
      (gather_rows_off + moe_accum_sel, 5 tensors/layer replacing
      3x64x26 per-expert H2D; TEMPURA_NO_MOE_SEL=1), and the K-only
      latent pool (V views of K, duplicate append write skipped;
      TEMPURA_NO_KV_KVIEW=1) — honest verdict: ~4% end-to-end WASHES
      (176.9 -> 170.5 s/8ch); nsys shows the walls are the f32 paged
      FA at pool width 1024 (45% of GPU time) and a 3.4M-launch
      host storm.  NEGATIVES (reverted, do not revisit): the TC
      attention kernel at D=1024 (slower, JIT pathological at other
      BR) and the exact-width 576 pool (cutile gather-scatter views
      are pow2-only).  Recorded levers: two-slice pow2 FA split,
      batched-across-heads absorb, device-side MoE routing, f16/e4m3
      latent pools — see docs/status 2026-12-01b.
      2026-12-01c (branch mla-fast2, merged with main @ ad67d28): the
      two recorded top levers LANDED plus one found post-round —
      `kernels/src/cutile_mla.rs` BATCHES the k_b absorb and v_b
      up-projection across heads (ONE launch per layer per op, strided
      reads via typed-width gather views, whole-blob f32 weights in
      MlaGpuState; TEMPURA_NO_MLA_BATCH=1 bisects), the FA is the
      FUSED two-slice split `cutile_flash_attn_heads_paged_mla`
      <BR,BC,KL,RD> (QK partials summed in-registers PRE-softmax — no
      combine pass; V/out at kv_lora width; the 576->1024 padding
      never read), and m=1 f32 GEMMs route through the GEMV kernels
      (the router + dense-down ran the BM=64 mma with 1 valid row —
      13,770 x ~240us = 38% of GPU time, now ~5us each).
      DeepSeek-V2-Lite 8-chunk wall 164.7 -> 59.7 s (2.86x same-session
      A/B), ppl IMPROVED 7.2963 -> 7.2902 = 0.9998x llama (0 NaN,
      deterministic); tiny-config logits held at 7.6e-6.  Remaining
      walls (nsys): the m=1 decode FA at BR=4 (57%) + the per-expert
      MoE GEMV chain — see docs/status 2026-12-01c.
      2026-12-02 (branch mla-fast4, round 4): the three recorded
      follow-ups LANDED — the grouped Q6K DOWN blob
      (q6k_gemv_sm120_kpar8_moe: the kpar8_db warp structure verbatim
      over a contiguous [n_experts, n, k_blocks, 53-u32] blob with
      device-read expert ids + per-slot silu rows; the per-expert
      encoding extracted as encode_q6k_padded and concatenated, so the
      blob bytes are IDENTICAL and the arm is bit-identical — probe
      arm 1b + nll byte-equal), DEVICE-SIDE MoE ROUTING
      (moe_route_sm120, a HAND-WRITTEN sm_120 PTX router: one warp per
      slot, smem scores/taken, host-exact sigmoid/softmax/selection-
      bias/stable-sort/weights_norm semantics with ex2.approx ulps;
      the m=1 fully-grouped decode arm never touches the host — the
      last per-layer router D2H is gone; NOTE the cutile JIT CANNOT
      compile this kernel shape — its type inference panics in
      generics.rs pointer instantiation across four restructures,
      recorded in docs/status 2026-12-02), and the
      mla_out_bufs/silu_bufs unbounded-growth fix (name-keyed
      grow-only + alias views, per-expert rotation cells, eviction
      caps; 16-chunk ppl clean where the round-3 state OOM'd at 8).
      Bisect chain: TEMPURA_NO_MOE_ROUTE -> TEMPURA_NO_Q6K_MOE_GROUPED
      -> TEMPURA_NO_MOE_GROUPED.  Gates: ppl 7.2937/7.2932 vs llama
      7.2916 (kernel arms bit-identical nll; routing ulp class), 0
      NaN, kernels 633, engine 275/275, probe-q6k-batch moe arms
      bit-identical, coherent server smoke.  Honest timing (same
      window): 92.1 -> 88.5 s wall, eval 33.3 -> 31.0 s — a MODEST
      round; the nsys re-attribution puts the next walls at the m=1
      split FA (35% of GPU time) and the launch/copy storm (614k
      launches + 294k D->D per 2-chunk profile) — see docs/status
      2026-12-02.
      2026-12-02b (branch mla-graph): **CUDA-GRAPH CAPTURE FOR THE m=1
      DECODE STEP** (the launch-storm structural fix) —
      `forward_mla_decode_graph` captures the full 27-layer step after
      a 3-step eager warm-up, every per-step value device-read (the FA's
      kv_len scalar written by the wrapper before each replay via the
      new paged_attn_inputs_no_write; the KV append through
      kv_scatter_write.copy_with_device_offset reading a device
      write-offset scalar — the plain append bakes the position; the
      rope tables' CONTENT refreshed in-place; the embedding in the
      shared d_embed).  Capture-legal dispatches: f32 m=1 GEMVs run
      the coalesced GEMV directly into the per-name mla_out_bufs pool
      (bit-identical, the copy-out D2D gone); q4k/q6k keep the
      pre-allocated shared-scratch kpar + copy-out; residual adds
      rotate two fixed cells (the eager reclaim cannot reuse a buffer
      that is still an input to the recorded add); non-SILU_B-divisible
      SiLU widths stage through pre-zeroed pad buffers (the eager path
      host-pads via D2H/H2D).  2026-12-08b (branch mlasite): the f32
      m=1 GEMV sites are PER-K_PAD SITED (`gemv_coalesced_into_sited`
      — mla_gemm_graph's capture arm, gemm_f32_m1_named (hybrid), and
      the eager g4_gemm_ple route via gemv_coalesced_sited_alloc;
      TEMPURA_NO_SITED_GEMV=1 bisects): the shared sites alternated
      k_pad 2048/16384 per layer on V2-Lite (54 probe misses per eager
      step; diagnosed LATENT — steady-state decode replays the graph,
      and every capture-time miss was an L1-warm hit, jit frozen at 45;
      extents like n NEVER reach the LaunchSite probe — DivHint clamps
      at 16 — so only k_pad (a generic) alternation matters).  tok/s
      unchanged 159, ppl gate held 1.0002x.  Eligibility = the DEFAULT arm only
      (every bisect env opts the graph off); TEMPURA_NO_MLA_GRAPH=1
      bisects the whole graph; any eager forward_mla (prefill)
      invalidates the cache (re-capture once per prefill chunk).
      BIT-IDENTICAL: 8-chunk ppl nll 3461.6401 EXACTLY on both arms
      (= the mla-fast4 recorded value), logits fingerprints equal, 0
      NaN.  DECODE 119 -> 161 tok/s (+35%, ITL 8.42 -> 6.20 ms); eval
      30.2 -> 26.2 s; ppl 7.2932 = 1.0002x llama held.  Open: the
      m>=2/serving batch path stays eager (the ragged-graph machinery
      is the template), the split-FA kernel wall remains.  See
      docs/status 2026-12-02b.
      2026-12-01d (branch mla-fast3): BOTH remaining walls LANDED —
      the decode FA is SPLIT-KV/flash-decoding
      (`cutile_flash_attn_heads_paged_mla_split` + the fixed-order
      `cutile_fa_mla_combine`; seq_len<=BR routes through it, auto
      splits = 256/n_heads, TEMPURA_MLA_FA_SPLITS bisects; the split
      kernel's m_i starts at finite -FLT_MAX because a range that
      STARTS on a fully-masked tile NaNs on -inf - (-inf)), and the
      MoE per-expert GEMV chain is GROUPED
      (`q4k_gemv_sm120_kpar8_moe`: one launch per layer per projection
      over the selected slots, expert ids from the device sel tensor,
      contiguous raw-Q4K blob that REPLACES the per-expert gate/up
      tensors via borrow_raw_parts alias views — duplicating both OOMs;
      per-slot Q6K downs + the slot-major `cutile_moe_weighted_rows`
      combine; TEMPURA_NO_MOE_GROUPED=1 bisects; probe arm in
      bench-probe-q4k-batch gates it bit-identical).  ppl gate PASS on
      every arm (0.9965-0.9975, 0 NaN, nll bit-stable); open:
      device-side routing, the grouped Q6K down blob, the mla_out_bufs
      unbounded growth — see docs/status 2026-12-01d.
- [x] MoE (top-k routing, Qwen-style weight naming)
- [x] BitNet b1.58 validated end-to-end vs microsoft/bitnet-b1.58-2B-4T-gguf

**Serving**
- [x] OpenAI-compatible chat/completions/completions/models/responses/
      embeddings/tokenize/detokenize; SSE streaming with include_usage
- [x] ragged no-graph batch decode (the multi-client serving path):
      ~23.5 ms/step at m=6 with ~440-token contexts (~255 tok/s aggregate;
      was 199 ms pre-2026-11-15, 47 ms after the sync-free + oxide-kernel
      fixes, 31 ms after the batch decode-attention + GPU argmax kernels,
      27 ms after the Q4K batch GEMV; 2026-11-16: Q4K AND Q6K projections
      (v/down + quantized lm_head) batched through bit-identical sm120
      m-loop batch kernels -- weights read once per batch, per-row
      numerics bit-exact vs the per-row GEMVs, bench-probe-q4k-batch /
      bench-probe-q6k-batch are the regression gates; the earlier
      stream-K/MMA batch kernels were DISABLED 2026-11-16 (numerically
      wrong -- see the 2026-11-16 status entry), then FIXED 2026-11-17
      (true m16n8k32 fragment mapping + Q4K nibble/dequant conventions,
      probe-gated at 1e-5, measured 3e-8 sum-order noise; re-enabled for
      the equal-position graph paths and evaluable on the no-graph path
      via TEMPURA_Q4K_BATCH_KERNEL=mma|streamk -- uniform across all m,
      composition-invariant + ppl-clean, but m=1 pays 47-88% so the
      DEFAULT stays the bit-identical kpar8 batch; see the 2026-11-17
      status entry for the measured trade-off) --
      sync-free scratch pool + kpar attention + the oxide BATCH
      decode-attention kernel (one launch per layer, grid (n_heads, m),
      bit-identical to per-request kpar) + GPU greedy argmax for
      pure-greedy sessions (sample+emit 11 ms -> ~8 us: the token is
      computed on-device, logits rows never downloaded) + the fused
      top-k-heap CPU sampler for sampled sessions (sample+emit 10.4 ms
      -> 0.87 ms at m=6/temp=0.8: O(n log k) selection instead of the
      full-vocab sort; GPU-side top-k kernel measured NOT worth building
      -- see the 2026-11-16 status entry); 2026-11-16c: m=1 ticks route
      through the single-seq CUDA graph on f16/e4m3 pools (bit-identity-
      pinned capture: kpar attention twins + per-row GEMVs + dtype
      kv_scatter_write twins + table RoPE -- the same kernels the
      generic path dispatches at m=1, so solo and batched decode are
      bit-identical; single-client 10.4 -> 5.2 ms/step short-ctx,
      9.0 -> 7.6 ms at 400-step ctx; TEMPURA_NO_M1_GRAPH=1 bisects; see
      the 2026-11-16c status entry); 2026-11-16d: m>=2 ticks route
      through position-synced RAGGED batch CUDA graphs on f16/e4m3
      pools, keyed (m, dtype), with EVERY per-step value device-read
      (per-row positions via in-graph RoPE row gathers, per-row KV write
      offsets + kv_lens + per-layer run base pointers re-uploaded per
      replay) -- batch-composition-INDEPENDENT (session churn never
      re-captures), new kv_scatter_write_rows{,_f16,_e4m3} per-row-
      offset batch scatter kernels (probe-gated bit-exact vs the twins),
      body bit-identity-pinned to the generic path (graph-routed and
      generic-routed checksums byte-identical, bench-ab-repro);
      m=6 21.6 -> 21.3 ms short-ctx, 23.8 -> 23.5 long -- a modest win,
      the m>=2 step is kernel-bound (see the 2026-11-16d status entry
      for the honest breakdown); TEMPURA_NO_M2P_GRAPH=1 bisects;
      2026-11-16e: the per-request RoPE chain REPLACED by ONE
      batched per-row rope launch per tensor (cutile_rope_rows_batch:
      strided source read, per-row gathered cos/sin rows, direct
      contiguous q_z/k_z writes, probe-gated bit-exact vs the
      per-request table rope) + the per-row-offset scatter append, in
      BOTH the generic and m>=2 graph paths on SHARED per-m buffers
      (op-for-op identical); m=6 21.4 -> 18.9 short / 23.9 -> 21.2 long
      = 317/283 tok/s; m=1 unchanged; TEMPURA_NO_BATCH_ROPE=1 bisects;
      see the 2026-11-16e status entry
- [x] Logprobs, top-logprobs, stop sequences, n completions, presence/
      frequency penalties, seed, max_completion_tokens alias
- [x] Tool/function calling (hermes/mistral/llama3 parsers + auto-detect),
      response_format (json_object/json_schema), guided decoding wired into
      tool_choice
- [x] Continuous batching with priority preemption + preemption-requeue,
      chunked prefill (512-token), prefix caching with cache_salt tenant
      isolation (WIRED 2026-12-08, branch prefix-cache — the 2026-06-16
      scaffolding was never referenced from the engine path until now;
      the GuideLLM round found multi-turn TTFT scaling with the FULL
      prompt length because of it).  Design: at admission the engine
      probes the SharedPrefixCache (hashed FULL-prompt entries keyed
      with the request's cache_salt; DRAM-side per-layer KV snapshots
      in the POOL'S OWN dtype, taken ASYNC after prefill — see below)
      for the longest token-id prefix match, reseeds the session's KV
      run with the matched span (CutileKvCache::reseed_prefix — the
      same dtype-cast upload swap_in uses, so f16/e4m3 pools round-trip
      bit-exactly), and prefills only the remainder (matched capped at
      prompt_len-1: the last token must forward for logits); the
      completed prompt's KV is stored after prefill.  LRU eviction
      under BOTH an entry cap (128) and a DRAM token budget
      (TEMPURA_PREFIX_CACHE_MAX_TOKENS, default 8192); probes are
      advisory (no ref_count pinning).  GUARDS: plain-attention
      families only (hybrid DeltaNet / qwen4 / MLA / gemma4 sessions
      carry state beyond KV — full re-prefill), EAGLE-head servers
      disable reuse (the head conditions on per-chunk taps).  Bisect:
      TEMPURA_NO_PREFIX_CACHE=1.  MEASURED (GuideLLM ShareGPT multi-turn, c=1, 8B Q4_K_M): TTFT
      p50 344->289 ms (-16%), p95 712->479 ms (-33%), 0 errors, decode
      unchanged.  THE STORE IS ASYNC + RAW-DTYPE + WOULD-ACCEPT
      (2026-12-09/10, branch prefix2 — the 2026-12-08e recorded
      follow-up CLOSED, see docs/status 2026-12-10): entries hold the
      KV in the POOL'S OWN dtype (`KvSnapshot`: raw f16/e4m3 bits, f32
      for f32 pools — halves D2H wire bytes + DRAM for the default
      f16 pool, lossless: bits->f32->RNE re-encode is the identity,
      GPU-pinned per dtype by
      test_prefix_snapshot_raw_bits_and_reseed_roundtrip); the
      post-prefill snapshot is DEVICE-STAGED (D2D into a
      snapshotter-owned staging slot on the engine stream THEN the D2H
      on the snapshot thread's own copy stream — TTFT includes one
      decode step past prefill and an on-stream D2H serializes behind
      it, the measured v1 residual; server/src/prefix_store.rs);
      `PrefixCacheTable::would_accept` skips provably-useless stores
      (over-budget / immediately-evicted / identical-replacement
      churn) BEFORE copying anything.  CONSISTENCY INVARIANT: the
      table insert happens only after the copy completes — an entry
      is never probe-able before its KV is resident in DRAM.  Slot
      ring (2 device staging slots, 256 MiB ceiling) with a sync
      fallback keeps the hit rate under backpressure; bisects
      TEMPURA_NO_ASYNC_PREFIX_STORE=1 (sync store) and
      TEMPURA_NO_PREFIX_STORE=1 (probe-only).  MEASURED: the wikitext
      no-reuse control is at PARITY with the cache OFF (+6% sync ->
      +2.5% v1-async -> ±0.5% final; probe-only == OFF), pp512 sheds
      its -5%, and ShareGPT keeps the multi-turn win (p50 -14..-20%
      across the within-window pairs, the final tip pair -20% on
      mean/p50/p95 with n=98 both arms; 86/98 hits, 80.2% of
      hit-request prompt tokens reused, ITL unchanged).  GATES: multi-turn
      warm-vs-cold equivalence (engine test + scripts/
      prefix-equivalence.sh on the 8B, PASS on every store revision:
      byte-identical completions + an observed hit + the
      repeat-prompt rewind arm), salt isolation, Verus token-budget
      proofs.  The draft-model spec path composes (the draft prefills
      its own cache); BLOCK-GRANULAR ENTRIES ASSESSED 2026-12-10
      (scripts/prefix-block-assess.py, the real derived ShareGPT
      profile): the full-prompt design covers a 65.1% static ceiling
      of turn>=1 prompt tokens while a 16-token block scheme reaches
      88.5% (x1.36 deeper — the delta is the GENERATED-REPLY spans,
      KV never stored today since only the prompt span is
      snapshotted) and stores each shared prefix ONCE (today O(N^2)
      re-storage: 731k vs 445k tokens for the 400-conv set) —
      recorded follow-up (requires storing decode-span KV; its
      storage-efficiency argument is stronger than its TTFT one);
      prefix reuse for the DRAFT and for non-plain families are
      recorded follow-ups)
- [x] Serving KV pool stores f16 by default (128 KiB/token GQA; ppl-gated
      2026-11-15: f16/f32 ratio 1.0003 on WikiText-2; TEMPURA_KV_F32=1
      restores f32).  e4m3 (FP8, 64 KiB/token, vLLM's production density)
      opt-in via TEMPURA_KV_DTYPE=e4m3 (ppl-gated: e4m3/f16 ratio 0.995;
      THE DENSITY FLOOR — the 2026-11-26 TurboQuant polar-quant ladder
      (CpuPolarQuant min/max + b-bit codes, bits {2,3,4} x group
      {32,64,128} simulated at the KV storage boundary, tools/fp8-sim
      TEMPURA_KV_SIM_SWEEP) found NO passing config: best 4:32 hits only
      1.33x e4m3 density at 90.8% MMLU agreement / ppl ratio 1.0194
      (250q confirmation: 89.6% agreement, same 1.0194 ratio) --
      both gates failed; 2-3 bits collapse outright — do not revisit
      min/max polar KV below 1 B/elem without a new scheme (outlier-aware
      scales, not per-group min/max);
      shared e4m3 bit-math helpers in tempura-kernels used by the cutile
      cast/prefill kernels, the oxide decode twins, and the mirror syncs.
      NOTE (2026-11-22, found via the spec-decode draft model — the first
      kv_dim-512 model on this path): d2d_into_pool's f16/e4m3 cast pads
      num_elems up to CAST_B for the grid; a src sized exactly num_elems
      FAILED the cast's src-extent check whenever num_elems was not a
      CAST_B multiple (odd token counts x kv_dim 512; kv_dim-1024 targets
      are always multiples -- the target path is bit-unchanged).  Fixed
      with a zero-padded f32 staging D2D (CutileKvCache::padded_cast_src);
      the pad tail is cast but never copied into the pool)
- [x] Dedicated engine thread (async HTTP ↔ sync SIMD isolation)
- [x] First-request JIT warm-up (2026-12-08, branch warmup):
      `warmup_family_forwards` runs real dummy forwards through the
      production entry points at weight-load (qwen4 bridge+res+graph,
      hybrid GDN m_pad ladder 2..512 + decode graph, MLA, gemma-4) —
      the standard family keeps warmup_gemms; the cutile JIT DISK
      CACHE (~/.cache/cutile/kernels, content-addressed, soft-fail,
      default-on) makes restarts skip compilation entirely and
      catches the stride-keyed residual specializations no
      deterministic warm-up can (75/75 disk hits measured, numerics
      bit-exact). Bisects: TEMPURA_NO_JIT_WARMUP / TEMPURA_NO_CUTILE_
      DISK_CACHE. The recorded "~44 s first request" was the
      pre-sited-GEMV LaunchSite thrash (stale); current first-request
      JIT is ~1.2 s (qwen4 35B) / ~2.7 s (Bonsai 4B), all moved to
      load time — see docs/status 2026-12-08.
- [x] Prometheus metrics, OpenTelemetry export (`otlp` feature), readiness,
      black-box /health/inference, API-key auth, timeouts, graceful shutdown
- [x] Deterministic replay via traces
- [x] Multi-rank TP serving (round 26): `--tp-world/--tp-rank/--tp-coord/
      --tp-ctrl` — rank 0 serves OpenAI-compatible HTTP through the sharded
      forward over the NIXL/UCX ring, workers execute broadcast frames;
      greedy (argmax collective) + sampled decode, non-streaming + SSE,
      session cap with 503s; gated TP-vs-TP text-identical + the
      tp_gate --tf teacher-forced anchor vs mono (#51 — the org-law
      bar: TP-vs-mono free-running greedy text is never asserted,
      the f32-association near-tie class diverges by design);
      scripts/tp-server-equivalence.sh; v1 single-session-per-step (no
      batch scheduler/prefix-cache/spec on the TP path — recorded scope)

**CPU inference**
- [x] llama.cpp ggml CPU backend translation (ops, repack, tinyBLAS sgemm,
      threadpool, flash attention, all quants) with C-vector cross-validation
- [x] BitNet decode/prefill persistent-thread paths: TL2 LUT GEMM (AVX2
      shuffle + AVX-VNNI dpbusd), I2S, fused RMSNorm+q8snap / residual+
      RMSNorm+q8snap, squared-ReLU, f16 KV cache (F16C), work-stealing tiles,
      L1-sized chunking; parity with bitnet.cpp (36 tok/s decode, 1.24GB on
      Lunar Lake; pp42 up to 2× bitnet.cpp)
- [x] staticpar hybrid spin/condvar pool, OpenMP GEMV variant (`openmp`)
- [x] BOLT post-link optimization (scripts/build-bolt.sh): +4% pp128
      (203→211 tok/s); Rust PIE forces BOLT lite mode — that is the ceiling
- [x] PGO workflow (scripts/build-pgo.sh); thin LTO only (fat LTO SIGSEGVs
      unsafe SIMD — see root Cargo.toml)
- [x] Parallel prefill attention (SCAFFOLD SIMD R1, 2026-12-11): the CPU
      fallback's seq>1 plain-attention rows (the ~49 s scalar slice of the
      dense-8B's 62.6 s pp512 forward) route through the bit-identical
      `par_attention_prefill` twin at both plain arms (f32 forward +
      forward_quantized; contiguous cache, not-windowed, not-paged guards;
      TEMPURA_NO_PAR_PREFILL bisect) — dispatch only, twin body untouched;
      the trait+DualPipeline architecture is the recorded R1.5 follow-up

**GPU inference (RTX 5090, Llama-3.1-8B Q4_K_M)**
- [x] cuTile forward pass, GPU-resident KV (D→D append), fused RMSNorm,
      on-device RoPE, batched flash attention
- [x] oxide GEMV: Q2_0, Q4K (dp4a), Q6K (dp4a kpar8 fallback + sm120
      register-exchange kpar8, default on sm_120 since 2026-10-29); oxide decode attn
- [x] sm_120a native PTX: q4k/q6k GEMV, fused gate+up SiLU, mma.sync batch
      GEMM, stream-K batch GEMM (persistent blocks, grid=SM_COUNT;
      NOTE: the stream-K PTX was DEAD ON ARRIVAL 2026-10-22..2026-11-12
      -- an invalid `mov.b16 %h, %r32` (b32 source into a b16 dest)
      made cuModuleLoadData fail rc=218 on every run, silently falling
      back to mma_batch; ALL batch numbers before 2026-11-12 were
      measured on the mma_batch fallback.  Fixed with the vector
      unpack `mov.b32 {%h0, %h1}, %r55`; ptxas-clean; first-ever
      streamk run 2026-11-12: batch M=1 223, M=2 245, M=4 409, M=5 471,
      M=8 609, M=16 811 tok/s -- all NaN-free + deterministic, at or
      above the mma_batch baselines, M=16 +2%.  RETRACTED 2026-11-16:
      bench-probe-q4k-batch showed BOTH the stream-K and mma_batch
      kernels misparse the Q4K sub-block nibble/scale layout (12-31% rel
      error vs the per-row kpar8 reference on random data) -- those
      numbers were internally consistent garbage; both kernels were
      disabled at the has_* level. FIXED 2026-11-17: the misparse was
      threefold (invented m16n8k32 fragment mapping -- the real one is
      tid=lane&3/gid=lane>>2 with D = mxf4 acc_coords; byte group mw%4
      with hi-select mw>=4 -> mw>>1 with odd-mw hi-select; nibble-8 with
      sc/32 -> raw nibble, raw 6-bit scales), both kernels now pass the
      probe at 2.8e-9..7.5e-8 (sum-order noise) and the mma variant
      measured m=6 19.2->14.3 ms short / 21.2->16.4 ms long on the
      no-graph path -- but uniform routing (composition invariance)
      costs m=1 47-88%, so the DEFAULT stays q4k_gemv_sm120_kpar8_batch
      (bit-identical per row to the per-row kpar8 GEMV; the no-graph
      serving path uses it since 2026-11-16; the fixed tensor-core
      kernels are selectable via TEMPURA_Q4K_BATCH_KERNEL and serve the
      equal-position graph paths)
- [x] CUDA graphs for single + batch decode (M=2..16+, dynamic
      max_batch_graph from VRAM), KV scatter-write (offset read on device —
      no per-step graph updates)
- [x] Native MXFP4 pipeline: E2M1+UE8M0 quant (CPU), on-GPU activation
      quant, tensor-core GEMM, all 7 projections, BF16 loader; 55.6 TFLOPS
      at M=64
- [x] Prefill fast path (2026-10-27): m>1 GEMMs run on-GPU -- tiled Q4K
      projections via MXFP4 quant + mxf4_batch_gemm_tiled in a single launch
      at full m_pad, Q6K tensors via the sm120 M-row batch GEMV chunked over
      rows (capped_batch_chunks); host-dequant fallback remains for
      incompatible strides. 408 tok/s pp128 (was 7 host-bound), TTFT P50
      314 ms, gap vs llama.cpp 7335 down to 18x. Verified: NaN-free,
      fresh-session logits bitwise-replay, A/B numerics vs exact-dequant
      max |logit| delta rel 0.10 (TEMPURA_BENCH_PREFILL_AB=1).
      TEMPURA_NO_GPU_PREFILL=1 bisects back to the host path.
- [x] Prefill attention on-device (2026-10-28): see open work for the
      current state (5816 tok/s pp128, TTFT P50 22.1 ms, 1.26x gap) --
      gather/flash/scatter kernel chain + scratch RoPE with cos/sin cache
      + pooled prefill norms/adds/SiLU + Q6K down_proj via MXFP4 (nsys-
      driven), TEMPURA_NO_GPU_ATTN bisect, latent stale-host-mirror fix.
- [x] Prefill precision quality mode (2026-11-17; DEFAULT since
      2026-11-21: exact -- see the 2026-11-21d flip note at the end of
      this item; 2026-11-19 exact route
      restructured to the mmq-class kernel q4k_mmq_batch_sm120 -- 128
      neurons x 32 tokens/CTA, cp.async smem staging, f16 scale
      pre-extraction, exact 2732 -> 4101 tok/s pp128, MMLU 62.8%/96.8%,
      ppl 8.0863; the exact-route default kernel, TEMPURA_Q4K_PREFILL_KERNEL
      =mma128 restores the bit-identical class): TEMPURA_PREFILL_PRECISION
      =exact opts prefill projections out of the MXFP4 tensor-core GEMM
      (E2M1 activation quant + Q6K->MXFP4 double-quantization concentrated
      a rel~0.1 logit band on single-prefill workloads: MMLU GPU 48.8% vs
      CPU 61.6%, agreement 58.0%). Exact routes Q4K through the
      bit-identical-per-row kpar8 batch GEMM + Q6K sm120 batch GEMV:
      MMLU GPU 62.8%, agreement 96.8%, PASS -- at 355 tok/s pp128 (vs 7790
      MXFP4, llama.cpp 7335), TTFT P50 360 ms. Opt-in only (20.6x prefill
      cost); default stays MXFP4. The old TEMPURA_NO_MXFP4=1 prefill
      capture-panic is GONE (prefill graph off by default since cuda-oxide
      v0.5.0; that switch now runs, on the 9 tok/s host-dequant path).
      ACCELERATED (2026-11-17d): both exact-mode sides route through NEW
      LARGE-m INT8 tensor-core kernels -- q4k_mma128_batch_sm120 (per-row
      numerics bitwise-equal to q4k_mma_batch_sm120) and
      q6k_mma128_batch_sm120 (Q8_1 activations = llama.cpp's Q6_K x Q8_K
      class; 2-mma k16 split for Q6K's per-16-element scales) -- up to 128
      rows per launch with the weight matrix read ONCE per launch (the
      16-row chunking re-read weights m/16 times, which dominated the cost).
      Exact mode: 2508 tok/s pp128, TTFT P50 51 ms (7.1x the 355 tok/s
      kpar8 route; 2.9x from llama.cpp's 7335); decode unchanged. Kernel
      choice under exact: TEMPURA_Q4K_PREFILL_KERNEL=kpar8|mma|streamk
      (default mma128 for m>16), TEMPURA_Q6K_PREFILL_KERNEL=sm120 (default
      mma128). Probe-gated: bench-probe-q4k-batch (mma128 arm: <= 1e-5 vs
      kpar per-row AND bitwise vs chunked mma16), bench-probe-q6k-batch
      (mma128 arm: random-data CPU f64 reference from the same quantized
      activations, cancellation-aware gate 1e-5 * sum|terms| -- a naive
      rel-to-result gate false-positives on cancellative sums).
      2026-11-20 (q6k mmq port, kernels/src/q6k_mmq_batch_sm120_ptx.rs):
      the q4k-mmq treatment ported to the Q6K side -- 128 neurons x 32
      tokens per CTA, single cp.async staging buffer, borrow-free SWAR s8
      unpack, f16 (d*sc) pre-extraction (one product rounding); the exact
      route's Q6K DEFAULT (TEMPURA_Q6K_PREFILL_KERNEL=mma128 bisects).
      Probe arm 4: bit-identical to the CPU mirror + 2e-3*abssum class
      band vs mma128. q6k stack 6.9 -> 4.64 ms/step, exact mode
      4101 -> 4381 tok/s pp128 (llama.cpp gap 1.7x); q4k_mmq now dominates
      the step (20.3 ms, 71%) -- f16x2 scale pipes / GLU fusion / k-split
      remain the levers to the 6000-tok/s default-flip bar.
      2026-11-21 (q4k mmq grid.z k-split, same module as q4k_mmq): CTA z
      owns a k-block range, partials combined by the fixed-order
      q4k_mmq_split_reduce entry (deterministic; S=1 = the unchanged
      unsplit path; S>1 changes only the f32 sum order -- probe-gated by
      the SPLIT arms + split CPU mirror). Engine heuristic is n-ONLY
      (composition invariance): k_proj S=8 (0.059 -> 0.019 ms), q/o S=5
      (0.060 -> 0.049), gate/up S=3 (0.157 -> 0.146); exact mode 4381 ->
      5189 tok/s pp128 (gap 1.4x); TEMPURA_Q4K_MMQ_SPLIT=0 bisects.
      2026-11-21b (q6k mmq k-split, the same pattern ported to
      q6k_mmq_batch_sm120 + forward_mmq_split_batch_d2d_rows; n-only
      heuristic slots<256 -> S=round(640/slots), lm_head stays unsplit --
      partials traffic dominates at n=128256; TEMPURA_Q6K_MMQ_SPLIT=0
      bisects; probe arm 4b, split mirror bit-identical): exact mode
      5189 -> 5584 tok/s pp128, llama.cpp gap 1.31x. 2026-11-21c: the
      two remaining epilogue levers measured as WASHES and SKIPPED with
      the numbers recorded (fma-form regroup 8079 vs scalar 8104
      projections-only tok/s; f16x2 packed pos 8028 -- the kernel is not
      fp-issue-bound; variants stay opt-in via
      TEMPURA_Q4K_MMQ_EPILOGUE=ffma|h2); GLU-fused writeback also
      skipped (the bar was met without it; the MXFP4 epilogue-read
      fusion negative result 2026-10-29 is the adjacent prior).
      DEFAULT FLIPPED (2026-11-21d): exact is now the DEFAULT prefill
      route (5584 tok/s pp128 = 1.31x of llama.cpp's 7335 at reference
      quality -- MMLU 62.4-63.6%/96.4-96.8% agreement, ppl ratio ~0.998,
      BETTER quality than llama.cpp's own default path); the MXFP4 fast
      path (7682 tok/s, MMLU 48.8% -- quality-failing for eval-class
      work) is demoted to opt-in via TEMPURA_PREFILL_PRECISION=mxfp4
      (code + selector kept: the right choice for quality-insensitive
      bulk prefill). The 6000-tok/s proxy bar was retired in favor of
      the real criterion -- the fork's remaining value at the final
      number -- see the 2026-11-21 status entry for the full rationale.
      2026-11-22 (differential-profiling round, PARITY ACHIEVED: exact
      7962 tok/s pp128 = 1.08x of llama.cpp's 7335, decode 216, det=OK --
      and now FASTER than the opt-in MXFP4 path at 7783, retiring the
      quality/speed fork outright for Q4_K_M): the per-kernel nsys
      differential vs llama.cpp (same GPU/model, their checkout 418f905
      at 9752 tok/s) showed our q4k_mmq 2.3x slower per shape on gate/up
      -- TWO root causes fixed: (a) J=32 token tiles restage the weights
      4x at m=128 (llama stages once per 128-token tile) -> new
      q4k_mmq_batch_sm120_j64/_j128 entries (J numerics-neutral, probe
      bit-identical to the same mirrors; n-only (J,S) table in the
      engine: n<=1024 (64,8), n<=4096 (64,5), else (64,5);
      TEMPURA_Q4K_MMQ_J bisects); (b) ncu on the j128 kernel: 6-way
      AVERAGE BANK CONFLICTS on the shared fragment loads (78% of
      wavefronts; all smem row strides were multiples of 32 words) ->
      PADDED STRIDES w_qs 128->144 B, a_qs 256->272 B, w_dm 32->36 B
      (lane gid*4+tid4's word lands in a distinct bank; per-shape gains
      gate/up 0.117->0.091 ms, q/o 0.045->0.031, k 0.018->0.014). Both
      treatments PORTED to q6k_mmq (w_raw 192->196, w_dsc 32->36;
      q6k stack +0.9 ms/step; probe arm 4c bit-identical to the mirror).
      The epilogue restructures RE-MEASURED at J=128 (ffma/h2 entries
      q4k_mmq_batch_sm120_ffma_j128/_h2_j128): STILL washes -- the
      kernel is bound by smem/load latency, not fp issue.
      TEMPURA_Q6K_MMQ_J bisects the q6k J.
      2026-11-28 (current-checkout differential round, gate-green after
      the battery caught a real multi-window aliasing bug in the
      quantize sharing -- see the 2026-11-28 status entry; llama's
      CURRENT tree (786da859) re-measured at 10077 +/- 260 tok/s pp128;
      three deltas landed taking exact 7959 -> 8263: (a) shared-quantize
      groups (q/k/v and gate/up replay ONE Q8_1 quantize per group via
      forward_mmq*_prequant entries; 7 -> 4 launches/layer), (b) the
      quantize_q8_1 kernel rewritten to 8 lanes/block x 4 elements/lane
      register packing (quantize 0.79 -> 0.28 ms/step -- now FASTER than
      llama's 0.35; per-element arithmetic + ds rowsum layout unchanged),
      (c) prefill paged flash attention BR=4 (sweep 4/8/16/32/64 = 8294/
      8370/8100-8283/8187/7367; BR=4 is byte-identical to BR=16's
      reduction order, BR=8 is +1% but a sum-order class change, opt-in
      TEMPURA_PAGED_BR). MEASURED WASHES: lm_head via q6k mmq at m=1
      (TEMPURA_LM_HEAD_MMQ=1) and the q6k kpar variant bisect
      (TEMPURA_Q6K_KPAR=db|mbar|kpar -- db stays).
      2026-11-30 (branch prefill-fa): TENSOR-CORE PAGED PREFILL
      ATTENTION -- cutile_flash_attn_heads_paged_tc (f16 operands, f32
      acc, llama's flash_attn_ext_f16 class) behind the unchanged paged
      interface; BR=64 (TEMPURA_PAGED_TC_BR sweep 16/32/64/128 =
      8463/8560/8789/8272 tok/s pp128), TEMPURA_NO_TC_ATTN=1 bisects
      (reproduces the f32 fingerprint 170508846785615 exactly).
      Exact-mode prefill 7335 -> 8777-8789 tok/s pp128 on the current
      host state (+20%; attention was the dominant mapped delta at
      0.63 ms/step).  Gates: bench-decode-ops 3b-tc class-band arm
      (max_abs 1.4e-4 vs CPU f32, gate 5e-3) + bitwise determinism,
      MMLU 97.6% agreement (f32 path 96.8% = baseline), pooled ppl
      1.0010x, 0 NaN; new prefill fingerprint 170463358745979 det=OK.
      Wired on the standard forward() f32-pool arm only (gemma-4/MLA
      keep the f32 kernel -- the TC kernel carries the window param,
      routing them is open work).  Remaining gap vs the current
      checkout: Q4K GLU-fused mmq epilogue (0.55 ms), lm_head 0.15,
      rope 0.09, host ~5%. NOTE: an
      unexplained environmental fingerprint/speed shift on fishtank
      (Nov 28 afternoon: pp128 fp 170452491303490 -> 170508846785615,
      ~7330 tok/s on the SAME tree; decode unchanged; ALL quality gates
      and bit-exact kernel checks green) is documented with its
      elimination chain in the status entry -- the prefill fingerprint
      is re-baselined to 170508846785615.
      2026-12-01 (branch glu-epilogue): the Q4K GLU-FUSED MMQ EPILOGUE
      LANDED -- `q4k_mmq_glu_batch_sm120_j64/_j128` +
      `q4k_mmq_glu_split_reduce` (kernels/src/q4k_mmq_batch_sm120_ptx.rs):
      gate+up of the SAME activation in ONE launch (double-accumulator,
      both weight regions + ONE shared activation set staged, B
      fragments/ds loaded once per tile and feeding BOTH mmas, silu(g)*u
      in the writeback; splits>1 through separate gate/up partials + a
      fused fixed-order reduce).  Engine: gemm_q4k_prefill_glu_batch
      (m>16, both weights Q4K n%128==0, wholesale fallback otherwise;
      TEMPURA_NO_GLU_MMQ=1 bisects; default J=128 S=3).  The GLU
      output buffer is EXACT-SIZE m*n (realloc on mismatch, the
      silu_mul discipline — a0a1436): a grow-only buffer silently
      broke variable-m workloads (down_proj's exact-size gate ->
      per-call host-dequant at 8.2 s/MMLU-question + wrong-row reads
      at 58.0% accuracy; constant-m pp128/ppl never exposed it — the
      MMLU gate caught it); partials keyed at the fixed 128-row cap.
      MEASURED (exact pp128, same-session baseline 7691): j128 S3
      8681-8728 (+13%; j64 S2 8185, j128 S1 8219, S2 7976, S4 8373, S5
      7994), decode unchanged; post-fix a0a1436 in the fast host
      state: 9860 tok/s pp128 det=OK (new fp 170541132943326), decode
      216, MMLU 96.8% agreement / GPU 62.4%, pooled ppl 8x512 GPU/
      llama 0.9996x, sanitizer gate PASS — see docs/status 2026-12-01
      +(5).  NUMERICS: the GEMM side is bit-clean
      (j64/j128 produce identical mismatch sets vs the unfused pair);
      the silu epilogue replicates the cutile op sequence but cutile's
      silu is a SASS-ONLY lowering (tileiras emits cubin with no PTX
      stage -- split-argument ex2 with FFMA.RM, unexpressible in PTX;
      MUFU.RCP+Newton division) so BIT-identity is structurally
      unreachable; the measured residual is <= 7e-10 abs / ~3.5e-6 rel
      on 1-6% of elements -- the mmq's own documented ulp/contraction
      class.  Probe arm 5d in bench-probe-q4k-batch gates it at 1e-5
      vs the on-device unfused sequence (168 arms, measured max 7e-10).
      A warp-split J=128 aspect was designed and rejected pre-landing
      (each half would need the full 128-neuron tile -> 2x accs --
      probe-confirmed mismatched pairing).  The remaining llama gap:
      lm_head 0.15, rope 0.09, host ~5%.
      2026-11-18 (kernel-efficiency pass, profile + llama.cpp mmq study in
      docs/status): quantize_q8_1 precomputes the Q8_1 block rowsum into
      the ds word's high bits (llama.cpp's Q8_1 ds layout; all other
      consumers read only the low f16) and q4k_mma128 reads it for the
      min term -- bit-identical numerics, ~40 fewer ops/tile; exact mode
      2508 -> 2732 tok/s pp128 (llama.cpp 7335 = 2.7x). A WIDE-neuron
      variant (q4k_mma128w, 64 neurons/block warp-owned, grid.y row
      split; opt-in via TEMPURA_Q4K_PREFILL_KERNEL=wide; probe arm
      mma128w gated <= 1e-5, sequential (kb,mw) accumulation so NOT
      bitwise vs mma16) measured a WASH vs mma128 at every shape with
      grid_y swept 1/2/4/8 -- the L2-activation-re-reading hypothesis is
      refuted; the mma128 class is bound by the per-mma f32 scale chain
      (~7 fp ops/output element vs llama.cpp mmq's ~4 with load-time
      (d*sc)/(dmin*mv) pre-extraction) + A-fragment global loads (mmq:
      smem staging + ldmatrix) + no fused GLU writeback. The
      default-flip bar (>= ~6000 tok/s at reference quality) is NOT met:
      exact stays opt-in, MXFP4 stays default (7771 tok/s, unchanged).
- [x] Benchmarks (2026-10-27, post-store-mapping-fix, RTX 5090, bench-batch
      all-M verified with NO bisect switches — NaN-free + fresh-cache replay
      bitwise): single-seq 134 tok/s decode, ITL 7.44 ms; prefill 408 tok/s
      pp128, TTFT P50 314 ms, logits fingerprint det=OK (bench-real-model);
      batch M=1 135, M=2 133, M=4 224, M=5 253, M=8 332, M=16 444 tok/s
      (llama.cpp single-seq reference: 209; pp128 reference: 7335).
      All M>=2 batch fingerprints were RE-BASELINED 2026-10-27: every earlier
      MXFP4 batch output was computed with the broken accumulator store
      mapping (see Decode correctness) and is retracted. Earlier same-day
      retraction (frozen-position RoPE, wrong FFN) still applies to anything
      measured before that.
- [x] Decode correctness (2026-10-27): fixed sm120 fused-silu format mismatch
      (fed native 36-u32 weights to a repacked-42-u32 kernel -> all-NaN logits
      since introduction; every prior bench computed garbage at full speed) and
      the cp.async cross-lane visibility race in the q6k sm120 kernels
      (wait_group is per-thread; needs bar.sync 0 after it, mbar variant now
      gated on k_blocks % 8 == 0). Third fix round (same day, found via the
      prefill det=MISMATCH hunt + compute-sanitizer): the mxf4 GEMM's
      hand-derived m16n8 accumulator store mapping was wrong (row =
      lane%16 + 8*(j/2) wrote up to 7 rows past every m16 tile into the
      cudaMallocAsync pool -- silent neighbor corruption at small grids,
      CUDA error 700 at ~896+ blocks; columns 4-7 never written). Every
      MXFP4 batch-decode output M>=2 was computed with it and is retracted.
      The canonical mapping (mma_frag::acc_coords: row = lane/4 + 8*(j>>1),
      col = 2*(lane%4) + (j&1)) is validated by a random-data CPU reference
      in tools/mxf4-gemv -- uniform-data tests cannot catch fragment-mapping
      bugs (any store permutation "passes", NaN comparisons are false).
      bench-real-model prints a NaN-tolerant logits fingerprint;
      TEMPURA_DEBUG_NAN=1 gives per-op NaN bisection;
      TEMPURA_NO_SM120_KPAR / TEMPURA_NO_SM120_Q6K / TEMPURA_NO_OXIDE_ATTN /
      TEMPURA_NO_DUAL_BLOCK / TEMPURA_NO_MXFP4 / TEMPURA_NO_FUSED_SILU /
      TEMPURA_NO_GPU_PREFILL are kernel-path bisect switches
      (TEMPURA_NO_SM120_Q6K=1 opts the sm120 q6k kpar8 GEMV back out to the
      dp4a baseline; it is default-ON since 2026-10-29). Divergence-hunting tooling added 2026-10-27: per-op bits_sum in
      the nan-trace, TEMPURA_DEBUG_SLICES (per-1k-element slice sums),
      bench-batch TEMPURA_BENCH_STEP_FP / TEMPURA_BENCH_ONLY_M /
      TEMPURA_BENCH_DUMP, and compute-sanitizer on the standalone repro —
      this is how the silu stream race, the gate/up aliasing, and the store
      mapping were localized.
      Second fix round (batch re-verification, same day): the M=2-hardcoded
      q6k sm120 batch kernel was rewritten as a generalized M-row two-phase
      kernel; MXFP4 activation quant got m_valid masking (stale m_pad rows
      poisoned the m16k32 tile scale); m=1 batch decode routes to the
      verified single-seq path; graph-replayed host launch scalars (kv_len,
      rope pos) were replaced by device-scalar indirection (d2d_gather_row
      + oxide_decode_attn reading kv_len from device) — frozen-position
      RoPE, a bug class determinism+NaN checks CANNOT catch; silu_mul runs
      on the caller's stream (private-stream race); kpar GEMVs write
      per-slot outputs (gate/up aliased the shared q8_out_scratch ->
      wrong FFN). Post-fix fishtank re-verification, NO bisect switches,
      run twice (incl. after the avx512 rustflags fix): every bench-batch M
      (1,2,4,5,8,16) NaN-free with bitwise-identical fresh-cache replay;
      single-seq 134 tok/s.

**Decoding strategies**: speculative (target+draft; SAMPLED/stochastic
acceptance landed 2026-11-28 (branch longtail) on the CPU
SpeculativeDecoder path: the standard Levy-Karp scheme — the draft
samples from its own seeded distribution, accept w.p. min(1, p_t/p_d),
rejection correction from the residual norm(max(p_t - p_d, 0)) —
output-equivalent IN DISTRIBUTION to plain sampling (exact-math gate:
30k-draw TV<0.02; the old naive rule fails it at TV=0.18; greedy
temperature=0 unchanged/byte-identical); the serving batch spec + EAGLE
paths remain greedy-only — recorded follow-up, EAGLE is the cheaper
extension since its head provides a draft distribution);
SERVING: greedy
speculative decoding via `--draft-model <draft.gguf>` — a second small
GPU model (e.g. Llama-3.2-1B for Llama-3.1-8B, same tokenizer family)
drafts K tokens (TEMPURA_SPEC_K, default 4... measured best K=3) and the
target verifies [last, d1..d_{K-1}] in ONE batch-decode-shaped forward
over the session's run (`CutileKvCache::spec_row_views`: per-row views
of one run — row r writes K/V at offset base+r and attends over exactly
base+r+1 tokens, so the verify runs the SAME decode-class kernels,
per-row bit-identical to plain decode) — OUTPUT-EQUIVALENT TO PLAIN
GREEDY DECODE BY CONSTRUCTION, gate `scripts/spec-equivalence.sh`
(spec ON vs OFF byte-identical, solo + 6 concurrent clients, PASS
2026-11-22 AND 2026-11-23 v2; mean accepted 2.8-2.9 at K=4, hist
[117,90,54,225]/486 session-cycles). v2 (2026-11-23) BATCHES the
cycles across sessions: all spec sessions' drafts run K BATCHED
forwards (m = live sessions) and ALL sessions verify in ONE
multi-session forward (`spec_verify_greedy_multi`: session i
contributes j_i spec-row-views of its own run — the per-row
kv_len/base/offset machinery composes across mixed sessions, gate-
proven). THROUGHPUT HONEST NEGATIVE (both v1 and v2): solo 0.72x
(71.7 -> 51.9 tok/s), multi-client 0.35x (453 -> 160 tok/s; v1
per-session was 0.27x). Attribution (per-engine-cycle, m=6): draft
38 ms (4 batched 1B steps -- the 1B's f32 lm_head is 1.05 GB = 47% of
its bytes), verify 75.6 ms for 24 rows = ~3.15 ms/row -- a verify row
costs the same as a plain decode row and does NOT amortize with m,
while plain batched decode already amortizes weight traffic across
sessions: the classic speculation win condition (memory-bound solo
decode) is absent at serving batch sizes. Verify chunking at
max_batch_graph measured WORSE (81.4 vs 75.6 ms, weights re-read per
chunk) -- reverted, recorded. Next levers: a cheaper draft (Q6K-
quantized draft lm_head at load, a 0.5B draft) and EAGLE/Medusa-style
draft heads on the target's hidden state (removes the K-draft-passes
floor). Speculation stays OPT-IN (--draft-model unset = off).
Sampled speculation (stochastic acceptance) is the other follow-up;
greedy-only, non-greedy requests decode normally; EAGLE-3 HEAD
(2026-11-26b, the recorded lever, SOLO path only): `--eagle-head <dir>`
loads a speculators-format EAGLE-3 checkpoint
(RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3) onto the target's
GPU model — one decoder layer + fc(3H) fusion conditioned on the
target's hidden states entering layers {2,16,29} (hidden-state TAPS in
five forward paths incl. the m=1 graph capture), host-Q6K weights
under an eagle.* namespace riding the oxide kpar GEMVs, own 1-layer KV
pool; drafts K tokens at ~0.4 ms/step (nearly-free drafting ACHIEVED),
verifies through the v1 spec_row_views machinery, teacher-forced
post-verify re-anchoring — gate `scripts/eagle-equivalence.sh`
(byte-identical solo, PASS) + acceptance telemetry; 2026-11-27 round:
the per-cycle PLAIN-STEP LOGIC BUG fixed (the caller treated "cycle ran
but request continues" as failure and took a full plain m=1 forward
after EVERY cycle — ~40% of tokens were plain steps; eagle_step_gpu now
returns Option<bool>), the verify cost DECOMPOSED by nsys (it already
replays the m2p ragged graph; the wall is the kpar8-class batch GEMV's
m-scaling: per-CTA compute-bound, ~2.9x at m=4 — a rows-parallel
grid-(m,n) variant `q4k_gemv_sm120_kpar8_batch_rp` measured a WASH
(weight re-reads do not L2-share; probe-gated, opt-in via
TEMPURA_Q4K_BATCH_KERNEL=rp) and the tensor-core escape is barred by
the verify's byte-identity contract), honest verdict 0.80x solo at K=4
/ 0.88x at K=3 (best; pure spec cycles, mean_emitted 1.64-1.75) vs
plain 74.4 tok/s — the remaining walls are the GEMM m-scaling and the
linear-chain acceptance (55% first-token rejection; draft trees remain
the recorded lever); TEMPURA_NO_EAGLE bisects, multi-client batches
keep plain decode), Medusa multi-token,
guided (json/json_schema), sampler chain (temperature/top-k/top-p/min-p/
typical-p/repeat/presence/frequency; decode path uses the fused top-k-heap
sampler -- O(n log k), token-identical to the full chain)

## Build & Test

```sh
cargo build              # build all workspace crates
                         # (.cargo/config.toml uses target-cpu=native only --
                         # never force +avx512* features: hosts without
                         # AVX-512 SIGILL, hosts with it get the full set
                         # from native anyway)
cargo test               # 1,282 test functions (15 ignored)
                         # NOTE: `cargo test --workspace` needs the CUDA
                         # toolkit on this host (bench-gpu, a workspace
                         # member, defaults to the cutile feature); on
                         # CPU-only hosts use --exclude tempura-bench-gpu
cargo kani --package tempura-kernels -Z unstable-options --ignore-global-asm
                         # The kernels/engine/server Kani harness sets (the
                         # self-maintaining plan jobs in kani.yml are the
                         # source of truth for the count; tp-ring's 9
                         # harnesses verify in the tp-ring crate repo's own
                         # CI since org #7). The flag is
                         # REQUIRED: the gemm->pulp dep contains global ASM
                         # that Kani 0.67 cannot compile (without it the
                         # job fails -- CI was silently red on this from
                         # 2026-06-15 until fixed 2026-11-05). Kani 0.67.0
                         # (matches CI) + rustup must be installed: the
                         # Fedora system rustc has no rustup, and cargo kani
                         # setup needs one (rustup default = 1.99.1 to match
                         # the system toolchain). The repo's
                         # rust-toolchain.toml pins the ORG FLOOR stable
                         # 1.101.0 (org #9 option b, 2026-12-31): the
                         # x86_64/CI surface — with ONE formalized
                         # exception, tracked debt #58: aarch64 (the GB10
                         # targets) resolves nightly-2027-01-01 via
                         # RUSTUP_TOOLCHAIN env pins in the GB10 build
                         # scripts (kernels' four NEON feature gates are
                         # E0554 on stable); the cargo-oxide flows env-pin
                         # their own toolchain (1.99.1, RUSTC_BOOTSTRAP=1).
                         # **ABSOLUTE BAN (USER DIRECTIVE,
                         # 2026-12-09): cargo kani / cbmc NEVER runs on the
                         # LAPTOP — not under a cap, not "just one harness",
                         # not ever. A local cargo kani OOM-killed the user's
                         # terminals twice on 2026-12-09; the user's words:
                         # "NO FUCKING CBMC LOCALLY". Local verification =
                         # cargo test + proptest ONLY. Kani/cbmc runs on
                         # FISHTANK only, ALWAYS under a memory cap + timeout:
                         #   systemd-run --user -p MemoryMax=32G \
                         #     -p MemorySwapMax=0 cargo kani ...
                         # (ulimit -v fallback if systemd-run is unavailable).
                         # A runaway harness must die at the cap, never
                         # threaten the box (2026-12-08: a tp-ring harness
                         # hit 111 GB on the 125 GB shared fishtank). Before
                         # writing a harness, check the documented CBMC wall
                         # classes (docs/status UPDATEs 4-18): symbolic-sized
                         # heap objects + symbolic trip counts are OUT of
                         # class -- fixed dims + pure integer arithmetic
                         # (the round-9 pattern) or the unit-test fallback.
./scripts/run-verus.sh   # 640 Verus proof functions, 84 modules
cargo run -p tempura -- --help   # CLI: serve, pull, list, inspect
cargo run -p tempura -- serve --model /path/to/model.gguf --port 8080
```

Note: `cargo test` compiles `tempura-kernels` with the `oxide-gemv` feature
(feature unification via tools/bench-gpu), so the oxide GEMV PTX must be
present in the kernels build out dirs — `scripts/gpu-remote.sh oxide` or the
manual copy loop in the GPU section provides them. All oxide crates use
the upstream backend (toolchain 1.99.1).

Benchmarks: `tools/bench` (HTTP throughput, llama.cpp-bench-style pp/tg),
`tools/bench-gpu` (bench-real-model, bench-batch, bench-mxfp4, bench-e2e,
bench-attn, bench-kernels, bench-speculative), `tools/compare` (A/B two
servers), `engine/benches` (custom `harness = false` timing benches, not
criterion). Results in `bench-*.json` at root.
THE TWO-LAYER BENCHMARK CONTRACT (2026-12-08, branch guidellm):
`tools/bench` is the DETERMINISTIC SYNTHETIC REGRESSION GATE — fixed
prompts, comparable across commits, catches perf regressions; its
absolute tok/s are "bench units" (the prompt under-tokenizes ~4x on
BPE/SPM, 2026-12-08c). `scripts/guidellm-bench.sh` is the
REALISTIC-PROFILE LAYER: GuideLLM (vllm-project/guidellm, venv at
/data/guidellm-datasets/venv on fishtank) drives the production
/v1/chat/completions path (SSE + engine thread + batch scheduler —
NEVER /v1/completions, which is non-streaming and bypasses the
scheduler) with REAL datasets at concurrency sweeps and reports
TTFT/ITL/TPOT/throughput distributions. Datasets (sources hash-pinned,
derived per-model via the serving tokenizer through /tokenize):
wikitext-single (completion-shaped spans of the eval train split,
p50 ~610-token prompts) and sharegpt-multi
(ShareGPT_V3_unfiltered_cleaned_split.json, turn-suffixed rows ->
GuideLLM conversation DAGs: turn N's prompt carries the model's own
prior replies = real multi-turn prefix pressure).
scripts/guidellm-summarize.py prints the per-concurrency distribution
tables from the JSON reports. Env: MAX_REQUESTS/MAX_DURATION/
MAX_SEQ_LEN/SHAREGPT_BUDGET/ALLOW_CPU_SERVERS (coexist with CPU-mode
servers when the GPU is free); single-instance + VRAM checks enforce
the standing rule.
PPL QUALITY GATE (2026-12-07 benchsplit): `scripts/ppl-gate.sh <model.gguf>
[corpus]` — the engine x device matrix redesign. Arms =
`bench-perplexity --engine tempura|llama --device cpu|cuda|npu` (npu =
tempura-only, #26: a zeolite-compiled static-window stateless genai blob
driven through zeolite's translated exec path on the Lunar Lake NPU;
`TEMPURA_NPU_BLOB` names the .blob, the positional model arg stays the
GGUF every arm shares, the record's artifact_* fields carry the executed
blob sha; opt-in pairings via PPL_GATE_PAIRS — `tempura/npu:tempura/cpu`
— never default, fail-closed on non-NPU hosts; runbook
`scripts/ppl-gate-npu.md`; the laptop builds with
`--no-default-features --features npu-intel`); each arm runs ONLY its
arm and writes a structured PplRecord JSON
(tools/bench-gpu/src/ppl_record.rs: git_sha, model/corpus sha256, eval
shape, nll/ppl, nan_steps, the active bisect env — a PASS computed on a
bisected arm is printed as such).  The runner launches CPU arms + ONE GPU
arm in parallel and `ppl-gate-join` computes the ratios FAILING CLOSED: a
missing member of any pairing = FAIL (the 2026-12-01 GLU vacuous-PASS
lesson), records disagreeing on git_sha/model hash/corpus/shape are
refused, and an npu record without artifact fields is refused. Pairings via `PPL_GATE_PAIRS` (default tempura/cuda vs llama/cuda
and tempura/cpu vs llama/cpu and tempura/cuda vs tempura/cpu, all 1.10);
`PPL_GATE_SCHED=auto|parallel|serial` (default auto: SERIAL when a
tempura/cpu arm is in the set — the 2026-12-07 A/B on Llama-3.1-8B, 32
chunks, measured naive parallel as a net LOSS, 6796s vs 5501s: the
all-core CPU arm inflated 5243->6789s under contention, more than the
~573s of overlap it hid; GPU-only pairings still parallelize);
`PPL_GATE_SERIAL=1` aliases serial. Validated 2026-12-07 on
Llama-3.1-8B Q4_K_M, 32 chunks: parallel-vs-serial nll EXACTLY equal
(tempura/cpu 7.2198 = the standing recorded value, GPU/CPU 0.9974x =
the standing 0.9977 class), missing-arm and model-hash-tamper runs FAIL
closed. The legacy monolithic bench-perplexity invocation (no
--engine/--device) still works (deprecated) for one-shot debugging incl.
the TEMPURA_PPL_PROBE bisect modes; its side-skip knobs
(TEMPURA_PPL_NO_CPU etc.) only apply there. **QWEN4 CUDA-ARM ERROR BAR
(2026-12-10f q4ppl): the tempura/cuda qwen4 arm is RUN-TO-RUN
NONDETERMINISTIC (rare prefill-ignition events, ±5-10 nll per 32-chunk
draw, ±15 nll day-to-day on the same tree) — record N>=3 runs mean ±
spread; never compare single draws across rounds. The tempura/cpu
anchor is exact (nll 14783.4942 reproducible).**
BENCH FINGERPRINT GATE (2026-12-09 benchport, EXTENDED 2026-12-10
branch benchmig): bench-real-model and bench-batch ALSO write structured
BenchRecords (`--out <record.json>` — ADDITIVE; the monolithic text
output the standing batteries grep is byte-identical either way;
tools/bench-gpu/src/bench_record.rs: git sha, model sha256 required
everywhere, device, shape, the active bisect env — a BISECTED pass is
visible — probe/decode + prefill fingerprints, det, NaN counts, per-M
batch rows incl. verified/det flags). Join runner `bench-gate-join` +
`scripts/bench-gate.sh <model.gguf>` compare records against baselines
in tools/bench-gpu/baselines/<model-stem>.{real-model,batch}.json:
fingerprints/argmax/NaN/det EXACT-OR-FAIL (deterministic by design);
tok/s INFORMATIONAL-WITH-THRESHOLD-WARN (outside BENCH_GATE_WARN_RATIO,
default 1.40, they WARN and never fail — box load; fingerprints carry
correctness); a baseline pinning NO fingerprint, a record without a
baseline for its bench, a passed baseline with no record (uncovered),
or a missing record/oxide-PTX file = FAIL-CLOSED (the q4k/q6k/gemv
oxide PTX are UNTRACKED build artifacts — a fresh checkout that lacks
them plus cp||true silently fell back to cuTile and produced argmax-
intact but bits_sum-wrong fingerprints; the script now refuses to run;
kernels/build.rs ADDITIONALLY hard-fails the build on a present-but-
trivial (<4096 B, non-empty) oxide PTX in OUT_DIR — include_bytes!
bakes a stub in at COMPILE time and no out-dir copy fixes it).
BENCH_GATE_SEED=1 registries a newly validated run's records as
baselines (verify the fingerprints by eye against the standing values).
Validated on Llama-3.1-8B Q4_K_M: decode 203820431232949 / prefill
170541132943326 det=OK 0 NaN EXACT (the standing oxadopt3 verdict);
tamper/covered/uncovered/missing-PTX runs all FAIL, clean dual join
rc=0. BENCHMIG EXTENSION (2026-12-10): bench-ab-repro + bench-decode-ops
write records too (BENCH kinds ab-repro/decode-ops — scenario checksum
vectors + per-op arms with bits fingerprints; join by name, EXACT-OR-
FAIL), driven via `BENCH_GATE_WITH_AB=1` / `BENCH_GATE_WITH_OPS=1`;
the kv-swap-ab-mini/-validate batteries compare per-client output
sha256 records via bench-gate-join (textual cmp stays the fallback);
`BENCH_GATE_STEM` overrides the baseline stem for generically-named
model files. SEEDED BASELINES (each validated by a second independent
bit-identical join run): 8B .ab-repro + .decode-ops; real-model
fingerprints for gemma-4-E2B-it-Q4_K_M, DeepSeek-V2-Lite-Q4_K_M,
Ternary-Bonsai-2-4B-Q2_0. NOT seeded: qwen4-35B — its bench-real-model
probe PANICS (qsa_topk n_visible=0 at the position-0 lone-token shape;
recorded engine bug, docs/status 2026-12-10 (4)); the kv-swap A/B
battery's swap-in starvation (never re-admits swapped sessions on
pools smaller than want+headroom; docs/status 2026-12-10 (5)) was
FIXED 2026-12-10b, branch swapfix — both batteries GREEN again
(mini + full 6-client validate, f16 + e4m3).
Sanitizer gate (GPU host): `bash scripts/sanitizer-gate.sh` (on fishtank,
repo root) runs compute-sanitizer memcheck over bench-probe-q4k-batch,
bench-probe-q6k-batch and bench-decode-ops, plus racecheck/initcheck on
the probes -- the OOB-read regression gate for the serving-path GEMV
kernels (2026-11-17: the kpar8 dual_block OOB reads passed every
numerics gate for weeks). Run it when touching any hand-written PTX
kernel or oxide host wrapper.

Two-machine workflow: the RTX 5090 lives on `fishtank.home.local`
(passwordless SSH); development happens on the laptop. `scripts/gpu-remote.sh`
drives the remote GPU host (any host: `GPU_REMOTE_HOST`): `status`
(pre-flight — enforces the never-run-multiple-instances rule), `sync [--wip]`
(source moves through git origin only; never `target/`, `.oxide-artifacts/`
or models; `--wip` pushes a snapshot of uncommitted work as `wip/<hostname>`),
`bench [--no-sync] BIN` (sync + tmux job + PTX re-copy after build), `run`,
`oxide`, `watch`/`log`/`results`/`stop`. Remote run scripts and logs live in
`~/.cache/tempura/gpu-remote/`, models in `~/.cache/tempura/models/` (a bare
model filename passed to `bench` resolves there). Env overrides:
`GPU_REMOTE_HOST`, `GPU_REMOTE_SESSION`, `GPU_REMOTE_BUSY_MB`/`_BUSY_UTIL`
(pre-flight thresholds), `GPU_REMOTE_ALLOW_PROCS=1` (skip the
no-other-instances check when idle CPU-mode servers live on the host). Full
usage: run the script with no arguments.
- STORAGE HYGIENE (2026-11-10 cleanup reclaimed ~160 GB across both hosts;
  these regrow silently): `.claude/worktrees/` accumulates one worktree +
  `worktree-agent-*` branch per agent session -- prune with
  `git worktree remove --force` + branch -D, but CHECK
  `git log --oneline main..<branch>` first (pre-landing versions of
  squash-merged work show as unmerged; compare by content --
  `git cat-file -e <tip>` + `git merge-base --is-ancestor <tip> main`
  audits a batch of tips). `target/debug` + `target/kani` (~55 GB on
  the laptop) and `tools/*/target` (the PTX lives at the crate ROOTS,
  tracked or regenerable -- cleaning target/ is safe) are fully
  regenerable; keep `target/release` (bench binaries) and the cuda-oxide
  backend .so (cuda-oxide/crates/rustc-codegen-cuda/target/release/
  librustc_codegen_cuda.so); its target/debug +
  target/x86_64-unknown-linux-gnu, the root cutile-rs/target and
  cuda-oxide/target are regenerable.

## Formal Verification

**Proof load is RISK-TIERED (policy 2026-12-23 — replaces the flat
"every property gets the strongest proof available" mandate, which put the
full battery on every item regardless of risk and starved feature
velocity).** The change's risk tier decides the verification that ships
WITH it; anything deferred goes to the VERIFICATION-DEBT BACKLOG
(docs/status/verification-debt.md) — a tracked first-class deliverable
that dedicated batch rounds burn down, never a silent skip.

- **TIER 0 — full battery.** Protocol state machines and wire formats,
  allocators/schedulers, packing roundtrips, anything with a
  well-formedness invariant that outlives one call, and new integer/bit
  machinery that later proofs build on — the classes where proofs caught
  the catastrophic bugs (SeqTracker epoch monotonicity, PageAssembler
  conservation, TQ2/I2S packing). The full set:
  1. **Add Kani harnesses** for bounded safety (no panics, no OOB) — any function
     with indexing arithmetic, buffer slicing, or integer overflow risk.
     **THE HARNESS-SHARD CONTRACT (owner directive, standing from 2026-12-10l):
     the unit of Kani verification is the SHARD — one component per harness
     (e.g. unpack/iq4xs, window, src1, driver-macrotile, microtile-MAC,
     microtile-epilogue, storeback). New harnesses are BORN split, and any
     monolith harness gets retro-split at the first touch of its file, so
     quick verifications run only on modified code. Every harness carries a
     row in `scripts/kani_manifest.tsv` (harness -> the source fns/regions
     it covers); `scripts/verify-delta.sh` derives a round's verification
     bill from CHANGED SOURCE REGIONS through the manifest (a changed fn
     pulls every harness whose row names it; a changed harness body pulls
     itself; uncovered changed fns fall back to the conservative same-file
     pull), and REFUSES fail-closed when a changed kani-bearing file holds
     a harness without a manifest row. Harnesses predating the contract are
     seeded row-by-row at first touch of its file.**
  2. **Add Verus proofs** for unbounded deductive properties — struct invariants,
     loop termination, state machine transitions, resource conservation, and all
     Kani harnesses that can be generalized (pure integer/bit, no f32/f64).
  3. **Add property tests** (proptest) for floating-point properties Kani/Verus
     can't handle — round-trip error bounds, monotonicity, NaN/Inf avoidance.
  4. **Implement `Verified*` traits** for any new struct with a well-formedness
     invariant — add `debug_assert!(well_formed())` in mutating methods.
  5. **Add inline `verus!{}` blocks** next to the real code when the proof mirrors
     the implementation closely — serves as documentation + compile-time syntax check.
  6. **Add a `VerifiedEquivalent` impl** for any new optimized kernel and a row
     in the `verified_equivalent_registry` test (kernel-verify).
  7. **Update `run-verus.sh`** with any new Verus module.
- **TIER 1 — reference-gated.** Model forwards, kernel numerics, loaders:
  bit-exactness/tolerance vs the standing reference (llama.cpp, the mono
  path, the CPU arm) + unit tests on the critical path; formal proofs
  only for genuinely novel index arithmetic, otherwise a debt entry.
  The empirical gates stay mandatory here — they, not the proofs, caught
  the internally-consistent-garbage kernels and the vacuous-PASS ppl gate.
- **TIER 2 — bisect + probe.** Perf work, wiring, plumbing, refactors
  that preserve an existing gate: unit tests plus a TEMPURA_NO_* bisect
  (or probe arm) so regressions localize; formal proofs to the backlog.

**Cross-tier rule:** a Tier-1/2 change that touches a Tier-0 structure
inherits Tier 0 for that structure. **Coverage rule:** `kani.yml` harness
counts are recorded per landing; a drop goes to the debt file in the same
commit so CI coverage never silently regresses. **Debt entry format:**
WHAT / WHY deferred / HOLDING GATE (cheapest check keeping it safe) /
TRIGGER (what upgrades it) / ADDED.

### Running Verification

```sh
cargo test                            # unit + property tests (1,282 tests)
./scripts/verify-delta.sh HEAD~1     # the round's Kani bill: changed regions
                                      # -> harnesses via scripts/kani_manifest.tsv
                                      # (prints the fishtank probe/solve recipe;
                                      # NEVER runs CBMC/Kani locally)
cargo kani --package tempura-kernels  # Kani: bounded model checking (326 harnesses)
                                      # -- full suite at the MERGE boundary only
./scripts/run-verus.sh               # Verus: deductive unbounded proofs (640 proof fns, 84 modules)
```

Kani 0.67.0 runs in CI on every PR and push (`.github/workflows/kani.yml`).

### Tools

| Tool | What it proves | Scope | When to use |
|------|---------------|-------|-------------|
| **Kani** | Safety (no panics, no OOB, no overflow) | Bounded instances (e.g. max_seq_len≤8) | Any function with indexing or arithmetic |
| **Verus** | Properties for ALL inputs (unbounded) via SMT | Integer/bit arithmetic, struct invariants, state machines | Everything Kani proves + struct lifecycle + composition |
| **TLA+** | State machine invariants + liveness (TLC) | BatchScheduler, speculative decoding | Multi-step protocol/state logic |
| **Property tests** | Probabilistic confidence for f32/f64 properties | Randomized (millions of inputs) | Float round-trip, monotonicity, NaN avoidance |
| **DualPipeline** | Numerical equivalence of two implementations | Kernel pairs, layer-by-layer, GPU vs CPU | Any optimized kernel vs its reference |
| **`Verified*` traits** | Impl-spec sync at compile time | Trait method signatures | Any struct with well-formedness invariant |
| **Inline `verus!{}`** | Documentation + syntax check | Same source file | Struct invariants, key algorithms |
| **Drift detection** | Struct field / function name sync | `run-verus.sh` script | Automatic on every Verus run |
| **C cross-validation** | Bit-exact match vs llama.cpp output | `tests-ggml/` vectors | ggml translation fidelity |

### Coverage Summary (2026-11-05, machine-counted)

**Kani:** 254 `#[kani::proof]` harnesses across kernels/ and engine/ —
attention, RMSNorm, RoPE, matmul, sampling, turboquant, quantized
(Q4K/Q5K/Q6K/Q2_0/TQ2/I2S/MXFP4 E2M1/UE8M0/NVFP4 UE4M3), KV cache (plain/paged/fp8),
model, speculative, disaggregated, weights, GGUF, GPU dispatch (grid dims,
buffer sizes, batch graph eligibility), tl2 LUT, deltanet, MoE, fused,
guided, ggml ops/repack/vec_dot/dequantize/quantize, MLA (absorbed index
math + rope), gemma4 (KV-slot indirection, per-slot head dims), deltanet
host (round-robin GQA, conv1d history), cutile pool-path mirrors, heap
sift primitives (topk fused sampler).

**Verus:** 84 modules, 640 proof functions — indexing safety for all Kani
harnesses that generalize (pure integer/bit), plus struct invariants, loop
proofs, state machines, GPU kernel decomposition, GQA head mapping, tensor
parallel sharding, causal masking, flash attention tiles, FP8/f16 encoding,
BitNet TQ2/I2S packing, MXFP4 bounds, NVFP4 UE4M3 encode/decode + split
layout, end-to-end pipeline composition, and
weight shape validation; `net_transfer.rs` (2026-12-05): PageAssembler
conservation for ALL inputs over the linear-scan model (no-double-count
pigeonhole, hydrated ⟺ complete, duplicates never increment).

**Property tests:** float-specific harnesses (e.g. `head_dim_scale_never_zero_division`,
`int8_dequant_bounded_error`, `q4k_dequant_value_bounded`) that require IEEE 754
reasoning beyond Verus/Kani capability.

**Shared trait contracts:** 6 `Verified*` traits in kernel-api — `VerifiedKvCache`,
`VerifiedPageAllocator`, `VerifiedBlockTable`, `VerifiedSession`,
`VerifiedPrefixCache`, `VerifiedDeltaNetState`. Implemented on real structs
with `debug_assert!(well_formed())`.

**Kani-only:** 1 runtime execution test (`cpu_allreduce_is_identity`) — requires
Vec allocation, not expressible in Verus. Float-dependent harnesses are covered
by proptest instead.

**vec_dot granularity (2026-12-09, Phase 0b):** `DualPipelineRunner::
compare_vec_dot` (kernel-verify) compares two vec_dot impls at the
(format, n) level via raw-byte closures — the scalar registry, the AVX2
fast paths, and future idiomatic twins all plug in as either side; the
AVX2-vs-scalar pair is a documented REASSOCIATION class (measured
<= 3.1e-7 rel, gated 1e-4; NOT bit-exact). The registry's first
quantized bit-exact row: `ScalarVecDotRegistry` vs `GgmlGenericVecDot`
(max_relative_error = 0.0 citing the bit-exact-only C-vector crossval
gate — the CpuPagedAttention 0.0 pattern; scoped to Q4_0/Q8_0/Q4_K/
Q5_K/Q6_K/Q2_K/Q3_K, NOT the SIMD paths). run-verus.sh binds all 14
quant BLOCK_*_SIZE layouts (blocks.rs field sums == consts == Verus
spec consts, + the Verus type_size offset decompositions) fail-closed.

### Setup

Verus requires a pre-built binary at `~/.local/verus/verus-x86-linux/verus`
(or set `VERUS_PATH`). Download from https://github.com/verus-lang/verus/releases.
The `verus-verified/` crate is standalone (own toolchain, own workspace) — do NOT
add it to the main workspace.

## Where things live

- `docs/status/current.md` — open work, verified gaps, latest session status
  (also advertised as the `status` reference). This is where session status
  updates go.
- `docs/status/verification-debt.md` — the tracked backlog of deferred
  proofs (risk-tiered policy, 2026-12-23). Batch proof rounds burn it down.
- **GitHub tracking (2026-12-23):** discrete work items are GitHub issues
  with initiative labels (tp-fabric, aarch64-port, qwen4-gpu, pd-disagg,
  mla-gpu, bonsai, model-support, serving, verification-debt, infra) on the
  org project **smgglrs-ai/projects/2 "Smgglrs AI Engineering"** (Initiative
  single-select field; Roadmap / Verification debt / Cross-project views;
  linked: tempura, dashi, zeolite, navra). STRICT DIVISION OF TRUTH to keep
  one source per concern: AGENTS.md = policy/architecture (what tempura IS),
  docs/status = session narrative with measurements (what happened),
  issues = the queryable index of discrete work items (what's next / open /
  deferred). Every issue cites its AGENTS.md/docs-status anchor; every
  landed round closes/updates its issues from the status entry. Never
  duplicate architecture or narrative content into issue bodies.
  dashi-attention/-batch/-blocks/-corpus are plain directories, NOT git
  repos (dashi + dashi-arms10 are worktrees of smgglrs-ai/dashi).
- `docs/history/` — archived status entries for completed work.
- `../zeolite` (SEPARATE repo, its own workspace; git-dep'd @ rev `2f9729e`
  behind the engine's `npu-intel` feature since #26 — the compiled-blob
  ppl-gate arm) — Rust-native Intel NPU stack: 1:1 translation of the Intel
  UMD, drop-in `libze_intel_npu.so.1` (Lunar Lake NPU 4000; only trusted
  binaries are firmware + kernel driver, validated by the l0diff
  differential harness). Started as tempura's NPU investigation; the
  `npu-intel` backend for eval-class work. Its TRANSLATION_PLAN.md
  hard rules (no stand-ins, line citations, pinned layouts, byte-diff gates)
  are load-bearing for any work there.
- `kernels/AGENTS.md` — cuda-oxide build recipes, backend `.so` caching, PTX
  copy loops, the mxf4-gemv cubin rebuild procedure and the stale-cubin
  warning. Loaded automatically when working under `kernels/`.
