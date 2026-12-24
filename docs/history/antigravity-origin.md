# The cuTile/oxide dual-path origin (2026-09-17)

tempura's two-GPU-path architecture (the cuTile JIT + oxide-PTX split the
engine implements today) originated in an Antigravity CLI session on
fishtank, 2026-09-17 → 09-18 (401 steps, workspace
~/Code/github.com/smgglrs-ai/tempura), prompted by NVIDIA's 2026-09-08
CUDA Rust announcement. The key decision ("cutile-rs runs on STABLE Rust
now; cuda-oxide needs pinned nightly" — owner: "Agree.") maps directly
onto the cuTile migration commits (8234492/a9e5f30, 2026-09-18).

The plan document (recovered 2026-12-23 from
fishtank ~/.gemini/antigravity-cli/, rescued to the org's
recovered-artifacts, moved here per its README) follows.

---
# Migrate MMA to Upstream `cuda_device::wmma` & Prototype Stable-Rust `cutile-rs` Pipeline

This plan organizes the execution of two parallel workstreams:
1. **Workstream 1 (SIMT Track)**: Upstream `cuda-oxide` MMA migration — replace legacy `ptx_asm!` / local marker functions in Tempura with upstream `cuda_device::wmma` (`mma_m16n8k16_*` and `ldmatrix_*`), while preserving our `!invariant.load` optimization.
2. **Workstream 2 (Tile Track)**: Prototype a stable-Rust GPU pipeline with `cutile-rs` (`cutile = "0.3.1"`) to evaluate a non-compiler-fork fallback path for dense GEMM on standard Rust 1.89+ with CUDA 13.3.

---

## User Review Required

> [!IMPORTANT]
> **VRAM Usage Consideration**:
> An `ollama` process (`PID 3138619`) is currently holding ~26.2 GiB of the 32.6 GiB VRAM on the RTX 5090 (`~5.5 GiB` free).
> Running end-to-end multi-gigabyte models during verification will require pausing or stopping Ollama, though kernel-level unit tests and tile matmul tests will run comfortably within the available 5.5 GiB.

> [!NOTE]
> **Toolchain Requirement**:
> `upstream/main` of `cuda-oxide` upgraded to `nightly-2026-08-28`. Migrating to upstream `wmma` will require switching the pinned toolchain in `cuda-oxide` and `tempura/rust-toolchain.toml` to `nightly-2026-08-28` (or installing it via rustup).
> In contrast, `cutile-rs` operates entirely on **stable Rust**.

---

## Open Questions

> [!NOTE]
> 1. For Workstream 1: Would you prefer rebasing our single unmerged commit `4d243275` (`!invariant.load`) on top of `upstream/main` into a branch named `upstream-sync`, or keeping `feat/multi-output-ptx-asm` intact and creating a new branch for the migration? *(We recommend creating a fresh branch `sync/upstream-wmma` in `cuda-oxide`).*
> 2. For Workstream 2: Should `cutile` be introduced as a cargo feature in `tempura-kernels` (`--features cutile`) alongside `cuda`, or in a separate standalone prototype crate under `crates/cutile-backend`? *(We recommend `--features cutile` in `tempura-kernels` to implement the existing `MatMul` trait directly).*

---

## Proposed Changes

### Workstream 1: Upstream `cuda-oxide` MMA Migration

#### [cuda-oxide repository: /home/fdupont/Code/github.com/NVLabs/cuda-oxide]

##### [NEW BRANCH] `sync/upstream-wmma`
- Branch from `upstream/main` (commit `7ce30ec7`).
- Cherry-pick / rebase `4d243275` (`feat: invariant.load metadata for read-only kernel loads`) to ensure texture cache path (`ld.global.nc`) remains active.
- Verify that `cuda_device::wmma::mma_m16n8k16_f32_f16` and `ldmatrix_*` are exposed and build cleanly with `nightly-2026-08-28`.

#### [tempura: kernels]

##### [MODIFY] [rust-toolchain.toml](file:///home/fdupont/Code/github.com/smgglrs-ai/tempura/rust-toolchain.toml)
- Update channel to `nightly-2026-08-28` to match upstream `cuda-oxide`.

##### [MODIFY] [tier1.rs](file:///home/fdupont/Code/github.com/smgglrs-ai/tempura/kernels/src/gpu/mma_sync/tier1.rs)
- Replace raw `ptx_asm!` in `m16n8k16_f32_f16`, `m16n8k16_f32_bf16`, and `m16n8k8_f32_tf32` with upstream intrinsics:
  - `cuda_device::wmma::mma_m16n8k16_f32_f16(c, a, b)`
  - `cuda_device::wmma::mma_m16n8k16_f32_bf16(c, a, b)`
  - `cuda_device::wmma::mma_m16n8k8_f32_tf32(c, a, b)`
- Adapt signatures or provide zero-cost adapters matching Tempura's `d: &mut [f32; 4]` calling pattern.

##### [MODIFY] [matmul_mma_kernel.rs](file:///home/fdupont/Code/github.com/smgglrs-ai/tempura/kernels/src/gpu/matmul_mma_kernel.rs)
- Update lines 168–205: Replace legacy downstream marker call `cuda_device::mma_sync::mma_sync_m16n8k16_f32_f16(&mut acc, &a, &b)` with upstream `cuda_device::wmma::mma_m16n8k16_f32_f16(acc, a, b)`.
- Use `cuda_device::wmma::ldmatrix_x4` / `ldmatrix_x2` for SMEM tile fragment loads where appropriate.

#### [tempura: tests-gpu]

##### [MODIFY] [test_pack.rs](file:///home/fdupont/Code/github.com/smgglrs-ai/tempura/tests-gpu/src/test_pack.rs)
- Eliminate manual `.reg` inline PTX deduplication workarounds; call `cuda_device::wmma::mma_m16n8k16_f32_f16`.
- Add test verifying identity and weighted tiles with the upstream intrinsic.

---

### Workstream 2: Prototype Stable-Rust GPU Pipeline with `cutile-rs`

#### [tempura: kernels]

##### [MODIFY] [Cargo.toml](file:///home/fdupont/Code/github.com/smgglrs-ai/tempura/kernels/Cargo.toml)
- Add optional dependency: `cutile = { version = "0.3.1", optional = true }`.
- Add feature `cutile = ["dep:cutile"]`.

##### [NEW] [cutile_gemm.rs](file:///home/fdupont/Code/github.com/smgglrs-ai/tempura/kernels/src/gpu/cutile_gemm.rs)
- Define a `#[cutile::module]` with a tile-based GEMM kernel `#[cutile::entry()] pub fn cutile_sgemm(...)` using `MappedPartitionMut` and `Tensor`.
- Implement `CutileMatMul` struct implementing Tempura's `MatMul` trait.
- Provide device allocation and launch helpers on standard stable Rust.

##### [MODIFY] [kernels/src/lib.rs](file:///home/fdupont/Code/github.com/smgglrs-ai/tempura/kernels/src/lib.rs)
- Export `cutile_gemm` when `cfg(feature = "cutile")` is enabled.

#### [tempura: tests-gpu or kernels/tests]

##### [NEW] [test_cutile_matmul.rs](file:///home/fdupont/Code/github.com/smgglrs-ai/tempura/kernels/tests/test_cutile_matmul.rs)
- Integration test running on stable Rust (`cargo test --features cutile`).
- Compare `CutileMatMul` output against `CpuMatMul` reference on arbitrary $[M, N, K]$ matrices with tolerance $\le 10^{-4}$.

---

## Verification Plan

### Automated Tests
1. **Toolchain check**:
   ```bash
   rustup toolchain install nightly-2026-08-28 --component rust-src rustc-dev clippy llvm-tools
   ```
2. **Workstream 1 Verification (cuda-oxide SIMT)**:
   ```bash
   # Rebuild oxide kernels and run GPU tests
   cargo oxide build --release
   cargo oxide run --bin tempura-tests-gpu
   ```
   - Verify `test_matmul_mma_bt_identity`, `test_matmul_mma_bt(32, 32, 16)`, `test_matmul_mma_bt(64, 64, 64)`, and `test_mma_raw`.
3. **Workstream 2 Verification (cutile-rs Tile)**:
   ```bash
   # Run on STABLE rust without cargo-oxide
   cargo test --package tempura-kernels --features cutile --test test_cutile_matmul
   ```
   - Verify numeric equivalence between `CutileMatMul` and `CpuMatMul`.

### Manual Verification
- Check GPU performance / telemetry via `nvidia-smi` during execution to ensure no memory leaks or unexpected launch failures.
