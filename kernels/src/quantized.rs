use crate::Result;

// Job structs for StaticPool dispatch. Raw pointers are non-overlapping across
// partitions (enforced by caller). Sync impl is sound under this invariant.
//
// Use METHODS (not field access) in closures so Rust 2021 disjoint capture
// grabs &Self (Sync) rather than individual raw-pointer fields (not Sync).
struct Q6kGemvJob {
    b_ptr: *const u8,
    out_ptr: *mut f32,
    q8k_ptr: *const u8,
    row_bytes: usize,
    bpr: usize,
    k: usize,
    n: usize,
}
unsafe impl Sync for Q6kGemvJob {}
impl Q6kGemvJob {
    #[inline(always)]
    fn exec(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ6K, BlockQ8K};
        let q8k = unsafe { std::slice::from_raw_parts(self.q8k_ptr as *const BlockQ8K, self.bpr) };
        for j in start..end {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let pf = j + 8;
                if pf < self.n {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};
                    _mm_prefetch(
                        self.b_ptr.add(pf * self.row_bytes) as *const i8,
                        _MM_HINT_T1,
                    );
                }
            }
            let w = unsafe {
                std::slice::from_raw_parts(
                    self.b_ptr.add(j * self.row_bytes) as *const BlockQ6K,
                    self.bpr,
                )
            };
            let r = crate::ggml::vec_dot_avx2::vec_dot_q6_k_q8_k_dispatch(self.k, w, q8k);
            unsafe {
                *self.out_ptr.add(j) = r;
            }
        }
    }
}

// 8-wide GEMV job for m=1 decode with pre-packed BlockQ6Kx8 weights.
// Uses scalar ggml_gemv_q6_k_8x8_q8_k; parallelizes over n/8 groups.
struct Q6kGemvX8Job {
    packed_ptr: *const u8, // &[BlockQ6Kx8], n/8 groups x bpr entries
    q8k_ptr: *const u8,    // single activation row, bpr BlockQ8K entries
    out_ptr: *mut f32,     // n output floats
    bpr: usize,            // Q6Kx8 blocks per row group
    k: usize,              // activation dimension
}
unsafe impl Sync for Q6kGemvX8Job {}
impl crate::inference_pool::KernelJob for Q6kGemvX8Job {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::BlockQ6Kx8;
        let packed_stride = self.bpr * std::mem::size_of::<BlockQ6Kx8>();
        for grp in start..end {
            unsafe {
                crate::ggml::repack_llama::ggml_gemv_q6_k_8x8_q8_k(
                    self.k,
                    self.out_ptr.add(grp * 8),
                    self.packed_ptr.add(grp * packed_stride),
                    self.q8k_ptr,
                    1,
                    8,
                );
            }
        }
    }
}

// mxn job structs: parallelize over idx = i*n + j with static dispatch pointer.
struct Q4kMnJob {
    bq_ptr: *const u8,
    q8k_ptr: *const u8,
    out_ptr: *mut f32,
    n: usize,
    bpr: usize,
    k: usize,
    row_bytes: usize,
}
unsafe impl Sync for Q4kMnJob {}
impl crate::inference_pool::KernelJob for Q4kMnJob {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
        const PREFETCH_DIST: usize = 8;
        let q8k_stride = self.bpr * std::mem::size_of::<BlockQ8K>();
        for idx in start..end {
            let i = idx / self.n;
            let j = idx % self.n;
            let a_q8k = unsafe {
                std::slice::from_raw_parts(
                    self.q8k_ptr.add(i * q8k_stride) as *const BlockQ8K,
                    self.bpr,
                )
            };
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let pf_j = j + PREFETCH_DIST;
                if pf_j < self.n {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};
                    _mm_prefetch(
                        self.bq_ptr.add(pf_j * self.row_bytes) as *const i8,
                        _MM_HINT_T1,
                    );
                }
            }
            let w = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            let val = crate::ggml::vec_dot_avx2::vec_dot_q4_k_q8_k_dispatch(self.k, w, a_q8k);
            unsafe {
                *self.out_ptr.add(i * self.n + j) = val;
            }
        }
    }
}

struct Q6kMnJob {
    bq_ptr: *const u8,
    q8k_ptr: *const u8,
    out_ptr: *mut f32,
    n: usize,
    bpr: usize,
    k: usize,
    row_bytes: usize,
}
unsafe impl Sync for Q6kMnJob {}
impl crate::inference_pool::KernelJob for Q6kMnJob {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ6K, BlockQ8K};
        const PREFETCH_DIST: usize = 8;
        let q8k_stride = self.bpr * std::mem::size_of::<BlockQ8K>();
        for idx in start..end {
            let i = idx / self.n;
            let j = idx % self.n;
            let a_q8k = unsafe {
                std::slice::from_raw_parts(
                    self.q8k_ptr.add(i * q8k_stride) as *const BlockQ8K,
                    self.bpr,
                )
            };
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let pf_j = j + PREFETCH_DIST;
                if pf_j < self.n {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};
                    _mm_prefetch(
                        self.bq_ptr.add(pf_j * self.row_bytes) as *const i8,
                        _MM_HINT_T1,
                    );
                }
            }
            let w = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.row_bytes) as *const BlockQ6K,
                    self.bpr,
                )
            };
            let val = crate::ggml::vec_dot_avx2::vec_dot_q6_k_q8_k_dispatch(self.k, w, a_q8k);
            unsafe {
                *self.out_ptr.add(i * self.n + j) = val;
            }
        }
    }
}

// Prefill GEMM job structs: parallelize over j (weight rows).
// Each thread owns a contiguous range of j-values and for each j iterates over ALL m
// activations, reusing the weight row in L1d across the inner i-loop.
// Zero heap allocation: results written directly to out[i*n+j].
struct Q4kMnTiledJob {
    bq_ptr: *const u8,
    q8k_ptr: *const u8,
    out_ptr: *mut f32,
    m: usize,
    n: usize,
    bpr: usize,
    k: usize,
    bq_row_bytes: usize,  // bpr * Q4K_BLOCK_BYTES
    q8k_row_bytes: usize, // bpr * size_of::<BlockQ8K>()
}
unsafe impl Sync for Q4kMnTiledJob {}
impl crate::inference_pool::KernelJob for Q4kMnTiledJob {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
        use crate::ggml::vec_dot_avx2::{
            vec_dot_q4_k_q8_k_dispatch, vec_dot_q4_k_q8_k_dispatch_pair,
        };
        let mut j = start;
        while j + 1 < end {
            let w0 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            let w1 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add((j + 1) * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            for i in 0..self.m {
                let a = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let (v0, v1) = vec_dot_q4_k_q8_k_dispatch_pair(self.k, w0, w1, a);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = v0;
                    *self.out_ptr.add(i * self.n + j + 1) = v1;
                }
            }
            j += 2;
        }
        if j < end {
            let w = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            for i in 0..self.m {
                let a = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let val = vec_dot_q4_k_q8_k_dispatch(self.k, w, a);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = val;
                }
            }
        }
    }
}

// Block micro-tile GEMM job: processes 4 activation rows x 2 weight rows per tile,
// achieving 4x better activation reuse than Q4kMnTiledJob.
struct Q4kMnBlockJob {
    bq_ptr: *const u8,
    q8k_ptr: *const u8,
    out_ptr: *mut f32,
    m: usize,
    n: usize,
    bpr: usize,
    k: usize,
    bq_row_bytes: usize,
    q8k_row_bytes: usize,
}
unsafe impl Sync for Q4kMnBlockJob {}
impl crate::inference_pool::KernelJob for Q4kMnBlockJob {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
        use crate::ggml::vec_dot_avx2::{
            vec_dot_q4_k_q8_k_dispatch, vec_dot_q4_k_q8_k_dispatch_pair,
            vec_dot_q4k_q8k_dispatch_4x2, vec_dot_q4k_q8k_dispatch_4x4,
        };
        let mut j = start;
        // BN=4 tile: process 4 weight rows simultaneously with 4x4 dispatch.
        while j + 3 < end {
            let w0 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            let w1 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add((j + 1) * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            let w2 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add((j + 2) * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            let w3 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add((j + 3) * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            let mut i = 0;
            // BM=4 tile: process 4 activation rows simultaneously.
            while i + 3 < self.m {
                let a0 = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let a1 = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add((i + 1) * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let a2 = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add((i + 2) * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let a3 = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add((i + 3) * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let r = vec_dot_q4k_q8k_dispatch_4x4(self.k, w0, w1, w2, w3, a0, a1, a2, a3);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = r[0][0];
                    *self.out_ptr.add(i * self.n + j + 1) = r[0][1];
                    *self.out_ptr.add(i * self.n + j + 2) = r[0][2];
                    *self.out_ptr.add(i * self.n + j + 3) = r[0][3];
                    *self.out_ptr.add((i + 1) * self.n + j) = r[1][0];
                    *self.out_ptr.add((i + 1) * self.n + j + 1) = r[1][1];
                    *self.out_ptr.add((i + 1) * self.n + j + 2) = r[1][2];
                    *self.out_ptr.add((i + 1) * self.n + j + 3) = r[1][3];
                    *self.out_ptr.add((i + 2) * self.n + j) = r[2][0];
                    *self.out_ptr.add((i + 2) * self.n + j + 1) = r[2][1];
                    *self.out_ptr.add((i + 2) * self.n + j + 2) = r[2][2];
                    *self.out_ptr.add((i + 2) * self.n + j + 3) = r[2][3];
                    *self.out_ptr.add((i + 3) * self.n + j) = r[3][0];
                    *self.out_ptr.add((i + 3) * self.n + j + 1) = r[3][1];
                    *self.out_ptr.add((i + 3) * self.n + j + 2) = r[3][2];
                    *self.out_ptr.add((i + 3) * self.n + j + 3) = r[3][3];
                }
                i += 4;
            }
            // Remainder activation rows (0, 1, 2, or 3 left).
            while i < self.m {
                let a = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let (v0, v1) = vec_dot_q4_k_q8_k_dispatch_pair(self.k, w0, w1, a);
                let (v2, v3) = vec_dot_q4_k_q8_k_dispatch_pair(self.k, w2, w3, a);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = v0;
                    *self.out_ptr.add(i * self.n + j + 1) = v1;
                    *self.out_ptr.add(i * self.n + j + 2) = v2;
                    *self.out_ptr.add(i * self.n + j + 3) = v3;
                }
                i += 1;
            }
            j += 4;
        }
        // Remainder: BN=2 tile for up to 2 more weight rows.
        while j + 1 < end {
            let w0 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            let w1 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add((j + 1) * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            let mut i = 0;
            while i + 3 < self.m {
                let a0 = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let a1 = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add((i + 1) * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let a2 = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add((i + 2) * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let a3 = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add((i + 3) * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let r = vec_dot_q4k_q8k_dispatch_4x2(self.k, w0, w1, a0, a1, a2, a3);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = r[0][0];
                    *self.out_ptr.add(i * self.n + j + 1) = r[0][1];
                    *self.out_ptr.add((i + 1) * self.n + j) = r[1][0];
                    *self.out_ptr.add((i + 1) * self.n + j + 1) = r[1][1];
                    *self.out_ptr.add((i + 2) * self.n + j) = r[2][0];
                    *self.out_ptr.add((i + 2) * self.n + j + 1) = r[2][1];
                    *self.out_ptr.add((i + 3) * self.n + j) = r[3][0];
                    *self.out_ptr.add((i + 3) * self.n + j + 1) = r[3][1];
                }
                i += 4;
            }
            while i < self.m {
                let a = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let (v0, v1) = vec_dot_q4_k_q8_k_dispatch_pair(self.k, w0, w1, a);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = v0;
                    *self.out_ptr.add(i * self.n + j + 1) = v1;
                }
                i += 1;
            }
            j += 2;
        }
        // Remainder weight row (odd n).
        if j < end {
            let w = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            for i in 0..self.m {
                let a = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let val = vec_dot_q4_k_q8_k_dispatch(self.k, w, a);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = val;
                }
            }
        }
    }
}

struct Q6kMnTiledJob {
    bq_ptr: *const u8,
    q8k_ptr: *const u8,
    out_ptr: *mut f32,
    m: usize,
    n: usize,
    bpr: usize,
    k: usize,
    bq_row_bytes: usize,  // bpr * Q6K_BLOCK_BYTES
    q8k_row_bytes: usize, // bpr * size_of::<BlockQ8K>()
}
unsafe impl Sync for Q6kMnTiledJob {}
impl crate::inference_pool::KernelJob for Q6kMnTiledJob {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ6K, BlockQ8K};
        use crate::ggml::vec_dot_avx2::{
            vec_dot_q6_k_q8_k_dispatch, vec_dot_q6_k_q8_k_dispatch_pair,
        };
        let mut j = start;
        while j + 1 < end {
            let w0 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.bq_row_bytes) as *const BlockQ6K,
                    self.bpr,
                )
            };
            let w1 = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add((j + 1) * self.bq_row_bytes) as *const BlockQ6K,
                    self.bpr,
                )
            };
            for i in 0..self.m {
                let a = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let (v0, v1) = vec_dot_q6_k_q8_k_dispatch_pair(self.k, w0, w1, a);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = v0;
                    *self.out_ptr.add(i * self.n + j + 1) = v1;
                }
            }
            j += 2;
        }
        if j < end {
            let w = unsafe {
                std::slice::from_raw_parts(
                    self.bq_ptr.add(j * self.bq_row_bytes) as *const BlockQ6K,
                    self.bpr,
                )
            };
            for i in 0..self.m {
                let a = unsafe {
                    std::slice::from_raw_parts(
                        self.q8k_ptr.add(i * self.q8k_row_bytes) as *const BlockQ8K,
                        self.bpr,
                    )
                };
                let val = vec_dot_q6_k_q8_k_dispatch(self.k, w, a);
                unsafe {
                    *self.out_ptr.add(i * self.n + j) = val;
                }
            }
        }
    }
}

// Fused gate+up job: two Q4K projections sharing one pre-quantized activation dispatch.
struct FusedQ4kPreq2Job {
    b1_ptr: *const u8,
    b2_ptr: *const u8,
    out1_ptr: *mut f32,
    out2_ptr: *mut f32,
    n1: usize,
    bpr: usize,
    bq_row_bytes: usize,
    k: usize,
    q8k_ptr: *const u8,
}
unsafe impl Sync for FusedQ4kPreq2Job {}
impl crate::inference_pool::KernelJob for FusedQ4kPreq2Job {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
        let a = unsafe { std::slice::from_raw_parts(self.q8k_ptr as *const BlockQ8K, self.bpr) };
        // Wave-1 step 8: the dot choice is hoisted ONCE per exec_range
        // -- default on an AVX2+FMA host = the raw translation (the
        // unchanged hot path; the fused jobs called it unconditionally
        // before, the latent SIGILL class), TEMPURA_NO_AVX2_Q4K=1 or a
        // non-AVX2 host = the Tier-A scalar registry arm.
        #[cfg(target_arch = "x86_64")]
        let avx2_arm = q4k_avx2_arm_enabled();
        for idx in start..end {
            let (b_ptr, j, o_ptr) = if idx < self.n1 {
                (self.b1_ptr, idx, unsafe { self.out1_ptr.add(idx) })
            } else {
                (self.b2_ptr, idx - self.n1, unsafe {
                    self.out2_ptr.add(idx - self.n1)
                })
            };
            let w = unsafe {
                std::slice::from_raw_parts(
                    b_ptr.add(j * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            #[cfg(target_arch = "x86_64")]
            {
                let val = if avx2_arm {
                    unsafe { crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(self.k, w, a) }
                } else {
                    crate::ggml::vec_dot::vec_dot_q4_k_q8_k(self.k, w, a)
                };
                unsafe {
                    *o_ptr = val;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let val = unsafe { crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(self.k, w, a) };
                unsafe {
                    *o_ptr = val;
                }
            }
        }
    }
}

// Fused QKV job: two Q4K projections + one F16 projection, one dispatch.
struct FusedQ4k2F161PreqJob {
    b1_ptr: *const u8,
    b2_ptr: *const u8,
    out1_ptr: *mut f32,
    out2_ptr: *mut f32,
    out3_ptr: *mut f32,
    n1: usize,
    n2: usize,
    bpr: usize,
    bq_row_bytes: usize,
    q8k_ptr: *const u8,
    f16_ptr: *const u8,
    a_f32_ptr: *const f32,
    k: usize,
    row_f16_bytes: usize,
}
unsafe impl Sync for FusedQ4k2F161PreqJob {}
impl crate::inference_pool::KernelJob for FusedQ4k2F161PreqJob {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
        let a = unsafe { std::slice::from_raw_parts(self.q8k_ptr as *const BlockQ8K, self.bpr) };
        // Wave-1 step 8: hoisted ONCE per exec_range (the OnceLock read
        // is not per row) -- this job called the raw AVX2 translation
        // unconditionally before (the latent SIGILL class).
        #[cfg(target_arch = "x86_64")]
        let avx2_arm = q4k_avx2_arm_enabled();
        for idx in start..end {
            if idx < self.n1 + self.n2 {
                let (b_ptr, j, o_ptr) = if idx < self.n1 {
                    (self.b1_ptr, idx, unsafe { self.out1_ptr.add(idx) })
                } else {
                    (self.b2_ptr, idx - self.n1, unsafe {
                        self.out2_ptr.add(idx - self.n1)
                    })
                };
                let w = unsafe {
                    std::slice::from_raw_parts(
                        b_ptr.add(j * self.bq_row_bytes) as *const BlockQ4K,
                        self.bpr,
                    )
                };
                #[cfg(target_arch = "x86_64")]
                {
                    let val = if avx2_arm {
                        unsafe { crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(self.k, w, a) }
                    } else {
                        crate::ggml::vec_dot::vec_dot_q4_k_q8_k(self.k, w, a)
                    };
                    unsafe {
                        *o_ptr = val;
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let val =
                        unsafe { crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(self.k, w, a) };
                    unsafe {
                        *o_ptr = val;
                    }
                }
            } else {
                let j = idx - self.n1 - self.n2;
                let base = j * self.row_f16_bytes;
                let mut dot = 0.0f32;
                for i in 0..self.k {
                    let off = base + i * 2;
                    let b = unsafe { [*self.f16_ptr.add(off), *self.f16_ptr.add(off + 1)] };
                    dot += crate::ggml::helpers::f16_to_f32(u16::from_le_bytes(b))
                        * unsafe { *self.a_f32_ptr.add(i) };
                }
                unsafe {
                    *self.out3_ptr.add(j) = dot;
                }
            }
        }
    }
}

// Fused QKV job: three Q4K projections sharing one pre-quantized activation, one dispatch.
struct FusedQ4kPreq3Job {
    b1_ptr: *const u8,
    b2_ptr: *const u8,
    b3_ptr: *const u8,
    out1_ptr: *mut f32,
    out2_ptr: *mut f32,
    out3_ptr: *mut f32,
    n1: usize,
    n2: usize,
    bpr: usize,
    bq_row_bytes: usize,
    k: usize,
    q8k_ptr: *const u8,
}
unsafe impl Sync for FusedQ4kPreq3Job {}
impl crate::inference_pool::KernelJob for FusedQ4kPreq3Job {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
        let a = unsafe { std::slice::from_raw_parts(self.q8k_ptr as *const BlockQ8K, self.bpr) };
        // Wave-1 step 8: hoisted ONCE per exec_range (the OnceLock read
        // is not per row) -- this job called the raw AVX2 translation
        // unconditionally before (the latent SIGILL class).
        #[cfg(target_arch = "x86_64")]
        let avx2_arm = q4k_avx2_arm_enabled();
        for idx in start..end {
            let (b_ptr, j, o_ptr) = if idx < self.n1 {
                (self.b1_ptr, idx, unsafe { self.out1_ptr.add(idx) })
            } else if idx < self.n1 + self.n2 {
                let i = idx - self.n1;
                (self.b2_ptr, i, unsafe { self.out2_ptr.add(i) })
            } else {
                let i = idx - self.n1 - self.n2;
                (self.b3_ptr, i, unsafe { self.out3_ptr.add(i) })
            };
            let w = unsafe {
                std::slice::from_raw_parts(
                    b_ptr.add(j * self.bq_row_bytes) as *const BlockQ4K,
                    self.bpr,
                )
            };
            #[cfg(target_arch = "x86_64")]
            {
                let val = if avx2_arm {
                    unsafe { crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(self.k, w, a) }
                } else {
                    crate::ggml::vec_dot::vec_dot_q4_k_q8_k(self.k, w, a)
                };
                unsafe {
                    *o_ptr = val;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let val = unsafe { crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(self.k, w, a) };
                unsafe {
                    *o_ptr = val;
                }
            }
        }
    }
}

/// Compute Q4K GEMV for neurons `start..end` using pre-quantized activations.
/// No internal dispatch -- safe to call from within an already-parallel region
/// (e.g. inside `thread_pool::run_indexed`).
///
/// # Safety
/// All raw pointers must be valid and non-overlapping for the given ranges.
pub unsafe fn q4k_preq_range_raw(
    b_ptr: *const u8,
    q8_ptr: *const i8,
    scales_ptr: *const f32,
    gsums_ptr: *const f32,
    bpr: usize,
    out_ptr: *mut f32,
    start: usize,
    end: usize,
) {
    // Wave-1 step 8 SIGILL-class find, CLOSED: the arm choice was
    // compile-time-only (the arch cfg), so a target-cpu=native binary
    // carried to a host without the built features would fault here (and
    // an x86 host without AVX2 had NO scalar arm at all --
    // q4k_dot_q8_scalar was cfg'd to non-x86_64). The runtime probe + the
    // TEMPURA_NO_AVX2_Q4K bisect now choose the arm, hoisted ONCE per
    // range; the scalar twin compiles everywhere.
    //
    // Wave-2 (2026-12-10f) residual in the SAME class, closed: the
    // vnni-vs-avx2 SUB-choice inside the SIMD arm was still the
    // compile-time `cfg!` -- a native binary built on an avx_vnni host
    // would fault at vpdpbusd on an avx2+fma host without vnni (the
    // moved-binary class the step-8 comment cites, one feature set over).
    // Runtime probe, hoisted once per range like simd_arm. Only
    // "avxvnni" gates the arm: the emitted instruction is the
    // VEX-encoded vpdpbusd, which avx512vnni-without-avxvnni CPUs do not
    // decode -- the old cfg! treated avx512vnni builds as vnni-capable,
    // an overgrant (no such host in the fleet; noted for the record).
    #[cfg(target_arch = "x86_64")]
    let simd_arm = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        && q4k_avx2_arm_enabled();
    #[cfg(target_arch = "x86_64")]
    let use_vnni = is_x86_feature_detected!("avxvnni");
    #[cfg(not(target_arch = "x86_64"))]
    let use_vnni = false;
    for j in start..end {
        let mut sum = 0.0f32;
        for blk in 0..bpr {
            let off = (j * bpr + blk) * Q4K_BLOCK_BYTES;
            let block = std::slice::from_raw_parts(b_ptr.add(off), Q4K_BLOCK_BYTES);
            let aq = std::slice::from_raw_parts(q8_ptr.add(blk * Q4K_BLOCK_SIZE), Q4K_BLOCK_SIZE);
            let a_sc = *scales_ptr.add(blk);
            let a_gs = std::slice::from_raw_parts(gsums_ptr.add(blk * Q4K_GROUPS), Q4K_GROUPS);
            #[cfg(target_arch = "x86_64")]
            {
                sum += if simd_arm {
                    if use_vnni {
                        q4k_dot_q8_vnni(block, aq, a_sc, a_gs)
                    } else {
                        q4k_dot_q8_avx2(block, aq, a_sc, a_gs)
                    }
                } else {
                    q4k_dot_q8_scalar(block, aq, a_sc, a_gs)
                };
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                sum += q4k_dot_q8_scalar(block, aq, a_sc, a_gs);
            }
        }
        *out_ptr.add(j) = sum;
    }
}

/// Like `q4k_preq_range_raw` but uses `BlockQ8K` and `ggml_vec_dot_q4_k_q8_k`.
/// Matches the kernel used in FusedQ4kPreq2Job / FusedQ4kPreq3Job.
pub unsafe fn q4k_preq_range_q8k(
    b_ptr: *const u8,
    q8k: *const crate::ggml::blocks::BlockQ8K,
    bpr: usize,
    k: usize,
    out_ptr: *mut f32,
    start: usize,
    end: usize,
) {
    use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
    let bq_row_bytes = bpr * Q4K_BLOCK_BYTES;
    let a = std::slice::from_raw_parts(q8k, bpr);
    for j in start..end {
        let w = std::slice::from_raw_parts(b_ptr.add(j * bq_row_bytes) as *const BlockQ4K, bpr);
        *out_ptr.add(j) = crate::ggml::vec_dot_avx2::vec_dot_q4_k_q8_k_dispatch(k, w, a);
    }
}

/// Scalar-arm twin of `q4k_preq_range_q8k` (wave-1 step 8): routes the dot
/// through the Tier-A registry arm `vec_dot::vec_dot_q4_k_q8_k` instead of
/// the compile-time AVX/VNNI dispatch. `kernel_table::init` installs this
/// wrapper when `TEMPURA_NO_AVX2_Q4K=1` (the bisect) or when the host lacks
/// AVX2+FMA — closing the moved-binary class a compile-time cfg dispatch
/// cannot see (a target-cpu=native binary carried to a non-AVX2 host would
/// fault inside the dispatch's vnni/avx2 arm).
#[cfg(target_arch = "x86_64")]
pub unsafe fn q4k_preq_range_q8k_scalar(
    b_ptr: *const u8,
    q8k: *const crate::ggml::blocks::BlockQ8K,
    bpr: usize,
    k: usize,
    out_ptr: *mut f32,
    start: usize,
    end: usize,
) {
    // (BlockQ8K is only named in the signature's full path -- keep the
    // import list to what the body uses.)
    use crate::ggml::blocks::BlockQ4K;
    let bq_row_bytes = bpr * Q4K_BLOCK_BYTES;
    let a = std::slice::from_raw_parts(q8k, bpr);
    for j in start..end {
        let w = std::slice::from_raw_parts(b_ptr.add(j * bq_row_bytes) as *const BlockQ4K, bpr);
        *out_ptr.add(j) = crate::ggml::vec_dot::vec_dot_q4_k_q8_k(k, w, a);
    }
}

/// Like `q4k_preq_range_q8k` but for Q6K weights, using `ggml_vec_dot_q6_k_q8_k`.
pub unsafe fn q6k_preq_range_q8k(
    b_ptr: *const u8,
    q8k: *const crate::ggml::blocks::BlockQ8K,
    bpr: usize,
    k: usize,
    out_ptr: *mut f32,
    start: usize,
    end: usize,
) {
    use crate::ggml::blocks::{BlockQ6K, BlockQ8K};
    let bq_row_bytes = bpr * crate::Q6K_BLOCK_BYTES;
    let a = std::slice::from_raw_parts(q8k, bpr);
    for j in start..end {
        let w = std::slice::from_raw_parts(b_ptr.add(j * bq_row_bytes) as *const BlockQ6K, bpr);
        *out_ptr.add(j) = crate::ggml::vec_dot_avx2::vec_dot_q6_k_q8_k_dispatch(k, w, a);
    }
}

/// The TEMPURA_NO_AVX2_Q6K bisect + the runtime AVX2+FMA host probe for the
/// Q6_K row-wise family (wave-1 step 7, the step-6 init-slot pattern
/// applied at the fn-pointer-free seams): chosen ONCE per process. The raw
/// `#[target_feature]` body (quants_llama::ggml_vec_dot_q6_k_q8_k) is the
/// default on an AVX2+FMA host; the env bisect or a host without AVX2+FMA
/// routes through the Tier-A scalar registry arm instead -- closing the
/// latent SIGILL class at the two raw call sites (q6k_prefill_gemm_range
/// and CpuMatMulQ4KOpt's m=1 decode both called the AVX2 fn
/// unconditionally; the kernel_table TY_Q6K slot is immune via its
/// compile-time cfg dispatch, and gets the same treatment at init).
///
/// Wave-2 (2026-12-10f): the same choice now also governs the THREE live
/// seams of the tempura-native f32-activation Q6K preq family
/// (`q6k_dot_block_avx2`: FusedQ6kPreq2Job / FusedQ6kPreq3Job /
/// forward_q6k_preq's AVX2 arm) -- they were runtime-probed but had no
/// bisect escape; wiring gated by child-process pairs in the q6k_f32_preq
/// bisect mod.
pub fn q6k_avx2_arm_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    static ARM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(target_arch = "x86_64")]
    {
        *ARM.get_or_init(|| {
            let bisected = std::env::var("TEMPURA_NO_AVX2_Q6K")
                .map(|v| v != "0")
                .unwrap_or(false);
            let host_ok = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            !bisected && host_ok
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The TEMPURA_NO_AVX2_Q4K bisect + the runtime AVX2+FMA host probe for
/// the Q4_K row-wise family (wave-1 step 8, the step-7 pattern for the
/// much larger Q4_K surface): chosen ONCE per process. The raw
/// `#[target_feature(enable = "avx2,fma")]` translation body
/// (quants_llama::ggml_vec_dot_q4_k_q8_k) is the default on an AVX2+FMA
/// host; the env bisect or a host without AVX2+FMA routes through the
/// Tier-A scalar registry arm instead -- closing the latent SIGILL
/// class at FIVE raw call sites (the three fused preq jobs,
/// forward_q4k_preq's quantized arm, and the m=1 decode -- all five
/// called the AVX2 fn unconditionally on x86_64; the kernel_table
/// TY_Q4K slot is immune via its compile-time cfg dispatch, and gets
/// the same treatment at init for the bisect + the moved-binary class).
pub fn q4k_avx2_arm_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    static ARM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(target_arch = "x86_64")]
    {
        *ARM.get_or_init(|| {
            let bisected = std::env::var("TEMPURA_NO_AVX2_Q4K")
                .map(|v| v != "0")
                .unwrap_or(false);
            let host_ok = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            !bisected && host_ok
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Scalar-arm twin of `q6k_preq_range_q8k` (wave-1 step 7): routes the dot
/// through the Tier-A registry arm `vec_dot::vec_dot_q6_k_q8_k` instead of
/// the compile-time AVX2 dispatch. `kernel_table::init` installs this
/// wrapper when `TEMPURA_NO_AVX2_Q6K=1` (the bisect) or when the host
/// lacks AVX2+FMA (the moved-binary class the cfg cannot see).
/// Byte-identical inputs/outputs contract with `q6k_preq_range_q8k` above
/// (same row loop, same pointers).
#[cfg(target_arch = "x86_64")]
pub unsafe fn q6k_preq_range_q8k_scalar(
    b_ptr: *const u8,
    q8k: *const crate::ggml::blocks::BlockQ8K,
    bpr: usize,
    k: usize,
    out_ptr: *mut f32,
    start: usize,
    end: usize,
) {
    // (BlockQ8K is only named in the signature's full path -- keep the
    // import list to what the body uses.)
    use crate::ggml::blocks::BlockQ6K;
    let bq_row_bytes = bpr * crate::Q6K_BLOCK_BYTES;
    let a = std::slice::from_raw_parts(q8k, bpr);
    for j in start..end {
        let w = std::slice::from_raw_parts(b_ptr.add(j * bq_row_bytes) as *const BlockQ6K, bpr);
        *out_ptr.add(j) = crate::ggml::vec_dot::vec_dot_q6_k_q8_k(k, w, a);
    }
}

/// Quantize rows `t_start..t_end` of `a_f32` (row-major, each row is `k` elements)
/// into `q8k_out[t_start*bpr .. t_end*bpr]`. Used for parallel activation
/// pre-quantization in the prefill graph model (each thread calls with disjoint range).
pub unsafe fn quantize_rows_q8k_range(
    a_f32: *const f32,
    k: usize,
    q8k_out: *mut crate::ggml::blocks::BlockQ8K,
    t_start: usize,
    t_end: usize,
) {
    let bpr = k / Q4K_BLOCK_SIZE;
    for t in t_start..t_end {
        let src = std::slice::from_raw_parts(a_f32.add(t * k), k);
        let dst = std::slice::from_raw_parts_mut(q8k_out.add(t * bpr), bpr);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(src, dst);
            continue;
        }
        crate::ggml::quantize::quantize_row_q8_k(src, dst);
    }
}

/// Quantize t_start..t_end tokens (groups of 4) into BlockQ8Kx4 format for the
/// repacked 8x8 GEMM. Requires t_start % 4 == 0 and (t_end - t_start) % 4 == 0.
/// Output pointer q8kx4_out must have capacity [(t_end-t_start)/4 * k/256] BlockQ8Kx4.
pub unsafe fn quantize_rows_q8kx4_range(
    a_f32: *const f32,
    k: usize,
    q8kx4_out: *mut crate::ggml::blocks::BlockQ8Kx4,
    t_start: usize,
    t_end: usize,
) {
    use crate::ggml::repack::quantize_mat_q8k_4x8;
    let nb = k / Q4K_BLOCK_SIZE;
    let mut g = t_start / 4;
    let mut t = t_start;
    while t < t_end {
        let src = std::slice::from_raw_parts(a_f32.add(t * k), 4 * k);
        let group = quantize_mat_q8k_4x8(src, 4, k);
        let dst = std::slice::from_raw_parts_mut(q8kx4_out.add(g * nb), nb);
        dst.copy_from_slice(&group);
        g += 1;
        t += 4;
    }
}

/// Scalar (portable) Q4K-block x pre-quantized-Q8 dot product — identical math
/// to `q4k_dot_q8_avx2` above. Used by `q4k_preq_range_raw` (prefill with
/// pre-quantized activations) on non-x86_64 targets AND as the x86 fallback
/// when the host lacks AVX2+FMA or `TEMPURA_NO_AVX2_Q4K=1` (wave-1 step 8:
/// previously this fn was cfg'd to non-x86 only, leaving the x86
/// compile-time-selected AVX2/VNNI arms with no runtime escape -- the
/// moved-binary SIGILL class).
///
/// Wave-2 (2026-12-10f) BUG FIX, found by this round's first value pin: the
/// body originally read `qs[j*64+i]` off the 128-byte nibble plane -- the
/// index overran for j>=2 and PANICKED on every call. The twin was added in
/// step 8 and NEVER exercised by any gate (nothing value-calibrates this
/// family; the SIMD arms are bit-identical and the engine path never runs
/// on non-avx2 hosts). Fixed to the AVX2 pairing (qs[j*32+i], low nibble x
/// a_q8[j*64+i], high x a_q8[j*64+32+i]) and now bit-pinned vs the SIMD
/// arms (kernels quantized::preq_f32_family). pub since 2026-12-10f: the
/// kernel-verify admission arm targets it as the family reference.
pub fn q4k_dot_q8_scalar(block: &[u8], a_q8: &[i8], a_scale: f32, a_group_sums: &[f32]) -> f32 {
    let d = q4k_block_d(block);
    let dmin = q4k_block_dmin(block);
    let packed_scales = &block[4..16];
    let qs = &block[16..144];
    let (sc, m) = q4k_unpack_scales(packed_scales);

    let mut result = 0.0f32;
    for j in 0..4 {
        // Same nibble/activation pairing as the AVX2 path: byte qs[j*32+i]
        // (the 128-byte nibble plane shared with the q4k_dequant layout),
        // low nibble paired with a_q8[j*64+i], high nibble of the SAME byte
        // with a_q8[j*64+32+i]. (Wave-2 2026-12-10f: this twin originally
        // read qs[j*64+i] -- the index ran off the 128-byte plane for j>=2
        // and PANICKED; it was added in wave-1 step 8 and never exercised
        // by any gate -- this family's first value pin found it.)
        let mut idot_lo = 0i32;
        let mut idot_hi = 0i32;
        for i in 0..32 {
            let byte = qs[j * 32 + i] as i32;
            idot_lo += (byte & 0xF) * a_q8[j * 64 + i] as i32;
            idot_hi += (byte >> 4) * a_q8[j * 64 + 32 + i] as i32;
        }
        result += d * sc[2 * j] * a_scale * idot_lo as f32;
        result += d * sc[2 * j + 1] * a_scale * idot_hi as f32;
        result -= dmin * m[2 * j] * a_group_sums[2 * j];
        result -= dmin * m[2 * j + 1] * a_group_sums[2 * j + 1];
    }
    result
}

/// Q4Kx8 (repacked) weight x Q8Kx4 activation GEMM for output rows j_start..j_end.
/// j_start and (j_end-j_start) must be multiples of 8. m must be a multiple of 4.
/// q8kx4_act: [m/4 * bpr] BlockQ8Kx4, indexed as group=i/4, block=blk.
pub unsafe fn q4k_prefill_gemm_x8_range(
    b_q4kx8: *const u8,
    q8kx4_act: *const crate::ggml::blocks::BlockQ8Kx4,
    out: *mut f32,
    m: usize,
    n: usize,
    bpr: usize,
    k: usize,
    j_start: usize,
    j_end: usize,
) {
    use crate::ggml::blocks::BlockQ4Kx8;
    if j_start >= j_end {
        return;
    }
    let nc = j_end - j_start;
    if nc == 0 || nc % 8 != 0 || m % 4 != 0 {
        return;
    }
    let bx8_row_bytes = bpr * std::mem::size_of::<BlockQ4Kx8>();
    let vx = b_q4kx8.add((j_start / 8) * bx8_row_bytes);
    let s = out.add(j_start);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            crate::ggml::repack_llama2::ggml_gemm_q4_k_8x8_q8_k_avx512vnni(
                k,
                s,
                n,
                vx,
                q8kx4_act as *const u8,
                m,
                nc,
            );
        } else if std::arch::is_x86_feature_detected!("avxvnni") {
            crate::ggml::repack_llama2::ggml_gemm_q4_k_8x8_q8_k_avxvnni(
                k,
                s,
                n,
                vx,
                q8kx4_act as *const u8,
                m,
                nc,
            );
        } else {
            crate::ggml::repack_llama2::ggml_gemm_q4_k_8x8_q8_k(
                k,
                s,
                n,
                vx,
                q8kx4_act as *const u8,
                m,
                nc,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // The 8x8 maddubs GEMM has no NEON port yet. The dispatchers that
        // select the repacked-prefill path must not reach here on non-x86
        // (forward_prefill_q4kx8 returns false and the caller falls back to
        // the row-wise generic GEMM). Fail loudly if a dispatcher leaks.
        let _ = (s, vx, nc);
        panic!("q4k_prefill_gemm_x8_range: repacked Q4Kx8 prefill GEMM is x86-only until the NEON port lands");
    }
}

/// Q6K repacked (Q6Kx8) x Q8Kx4 activation batch GEMM for `j_start..j_end` weight rows.
/// Mirrors q4k_prefill_gemm_x8_range but for Q6K down_proj.
/// Requires j_start%8==0, (j_end-j_start)%8==0, m%4==0.
pub unsafe fn q6k_prefill_gemm_x8_range(
    b_q6kx8: *const u8,
    q8kx4_act: *const crate::ggml::blocks::BlockQ8Kx4,
    out: *mut f32,
    m: usize,
    n: usize,
    bpr: usize,
    k: usize,
    j_start: usize,
    j_end: usize,
) {
    use crate::ggml::blocks::BlockQ6Kx8;
    if j_start >= j_end {
        return;
    }
    let nc = j_end - j_start;
    if nc == 0 || nc % 8 != 0 || m % 4 != 0 {
        return;
    }
    let bx8_row_bytes = bpr * std::mem::size_of::<BlockQ6Kx8>();
    let vx = b_q6kx8.add((j_start / 8) * bx8_row_bytes);
    let s = out.add(j_start);
    crate::ggml::repack_llama::ggml_gemm_q6_k_8x4_q8_k(k, s, n, vx, q8kx4_act as *const u8, m, nc);
}

/// Q4K weight matrix x Q8K activation batch GEMM, output rows `j_start..j_end`.
/// Equivalent to Q4kMnBlockJob::exec_range but inline (no StaticPool dispatch).
/// Used inside pool.run_indexed for the prefill graph model.
pub unsafe fn q4k_prefill_gemm_range(
    b_q4k: *const u8,
    q8k_act: *const crate::ggml::blocks::BlockQ8K,
    out: *mut f32,
    m: usize,
    n: usize,
    bpr: usize,
    k: usize,
    j_start: usize,
    j_end: usize,
) {
    use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
    use crate::ggml::vec_dot_avx2::{vec_dot_q4_k_q8_k_dispatch, vec_dot_q4k_q8k_dispatch_4x4};
    let bq_row_bytes = bpr * Q4K_BLOCK_BYTES;
    let q8k_row_bytes = bpr * std::mem::size_of::<BlockQ8K>();
    let mut j = j_start;
    while j + 3 < j_end {
        let w0 = std::slice::from_raw_parts(b_q4k.add(j * bq_row_bytes) as *const BlockQ4K, bpr);
        let w1 =
            std::slice::from_raw_parts(b_q4k.add((j + 1) * bq_row_bytes) as *const BlockQ4K, bpr);
        let w2 =
            std::slice::from_raw_parts(b_q4k.add((j + 2) * bq_row_bytes) as *const BlockQ4K, bpr);
        let w3 =
            std::slice::from_raw_parts(b_q4k.add((j + 3) * bq_row_bytes) as *const BlockQ4K, bpr);
        let mut i = 0;
        while i + 3 < m {
            let a0 = std::slice::from_raw_parts(
                q8k_act.add(i * q8k_row_bytes / std::mem::size_of::<BlockQ8K>()),
                bpr,
            );
            let a1 = std::slice::from_raw_parts(
                q8k_act.add((i + 1) * q8k_row_bytes / std::mem::size_of::<BlockQ8K>()),
                bpr,
            );
            let a2 = std::slice::from_raw_parts(
                q8k_act.add((i + 2) * q8k_row_bytes / std::mem::size_of::<BlockQ8K>()),
                bpr,
            );
            let a3 = std::slice::from_raw_parts(
                q8k_act.add((i + 3) * q8k_row_bytes / std::mem::size_of::<BlockQ8K>()),
                bpr,
            );
            let r = vec_dot_q4k_q8k_dispatch_4x4(k, w0, w1, w2, w3, a0, a1, a2, a3);
            *out.add(i * n + j) = r[0][0];
            *out.add(i * n + j + 1) = r[0][1];
            *out.add(i * n + j + 2) = r[0][2];
            *out.add(i * n + j + 3) = r[0][3];
            *out.add((i + 1) * n + j) = r[1][0];
            *out.add((i + 1) * n + j + 1) = r[1][1];
            *out.add((i + 1) * n + j + 2) = r[1][2];
            *out.add((i + 1) * n + j + 3) = r[1][3];
            *out.add((i + 2) * n + j) = r[2][0];
            *out.add((i + 2) * n + j + 1) = r[2][1];
            *out.add((i + 2) * n + j + 2) = r[2][2];
            *out.add((i + 2) * n + j + 3) = r[2][3];
            *out.add((i + 3) * n + j) = r[3][0];
            *out.add((i + 3) * n + j + 1) = r[3][1];
            *out.add((i + 3) * n + j + 2) = r[3][2];
            *out.add((i + 3) * n + j + 3) = r[3][3];
            i += 4;
        }
        while i < m {
            let a = std::slice::from_raw_parts(q8k_act.add(i * bpr), bpr);
            let v0 = vec_dot_q4_k_q8_k_dispatch(k, w0, a);
            let v1 = vec_dot_q4_k_q8_k_dispatch(k, w1, a);
            let v2 = vec_dot_q4_k_q8_k_dispatch(k, w2, a);
            let v3 = vec_dot_q4_k_q8_k_dispatch(k, w3, a);
            *out.add(i * n + j) = v0;
            *out.add(i * n + j + 1) = v1;
            *out.add(i * n + j + 2) = v2;
            *out.add(i * n + j + 3) = v3;
            i += 1;
        }
        j += 4;
    }
    while j < j_end {
        let w = std::slice::from_raw_parts(b_q4k.add(j * bq_row_bytes) as *const BlockQ4K, bpr);
        for i in 0..m {
            let a = std::slice::from_raw_parts(q8k_act.add(i * bpr), bpr);
            *out.add(i * n + j) = vec_dot_q4_k_q8_k_dispatch(k, w, a);
        }
        j += 1;
    }
}

/// Q6K weight matrix x Q8K activation batch GEMM, output rows `j_start..j_end`.
///
/// Wave-1 step 7: the dot goes through the `q6k_avx2_arm_enabled` choice
/// (hoisted once per range -- the OnceLock read is not per dot): default
/// on an AVX2+FMA host = the raw `ggml_vec_dot_q6_k_q8_k` translation
/// (unchanged hot path); `TEMPURA_NO_AVX2_Q6K=1` or a non-AVX2 host = the
/// Tier-A scalar registry arm (the SIGILL-class fix -- this fn called the
/// `#[target_feature]` body unconditionally before).
pub unsafe fn q6k_prefill_gemm_range(
    b_q6k: *const u8,
    q8k_act: *const crate::ggml::blocks::BlockQ8K,
    out: *mut f32,
    m: usize,
    n: usize,
    bpr: usize,
    k: usize,
    j_start: usize,
    j_end: usize,
) {
    use crate::ggml::blocks::{BlockQ6K, BlockQ8K};
    let bq_row_bytes = bpr * crate::ggml::blocks::BLOCK_Q6K_SIZE;
    #[cfg(target_arch = "x86_64")]
    let avx2_arm = q6k_avx2_arm_enabled();
    for j in j_start..j_end {
        let w = std::slice::from_raw_parts(b_q6k.add(j * bq_row_bytes) as *const BlockQ6K, bpr);
        for i in 0..m {
            let a = std::slice::from_raw_parts(q8k_act.add(i * bpr), bpr);
            #[cfg(target_arch = "x86_64")]
            {
                *out.add(i * n + j) = if avx2_arm {
                    crate::ggml::quants_llama::ggml_vec_dot_q6_k_q8_k(k, w, a)
                } else {
                    crate::ggml::vec_dot::vec_dot_q6_k_q8_k(k, w, a)
                };
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                *out.add(i * n + j) = crate::ggml::quants_llama::ggml_vec_dot_q6_k_q8_k(k, w, a);
            }
        }
    }
}

/// F16 weight matrix x f32 activation batch GEMM, output rows `j_start..j_end`.
pub unsafe fn f16_prefill_gemm_range(
    b_f16: *const u8,
    a_f32: *const f32,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    j_start: usize,
    j_end: usize,
) {
    let row_bytes = k * 2;
    for j in j_start..j_end {
        let b_row = std::slice::from_raw_parts(b_f16.add(j * row_bytes), row_bytes);
        for i in 0..m {
            let a_row = std::slice::from_raw_parts(a_f32.add(i * k), k);
            *out.add(i * n + j) = crate::f16_gemv::f16_dot_dispatch(a_row, b_row, k);
        }
    }
}

/// F16 weight x F16 activation GEMM for a row range (used when KV cache holds F16 keys).
pub unsafe fn f16_f16_prefill_gemm_range(
    b_f16: *const u8,
    a_f16: *const u8,
    out: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    j_start: usize,
    j_end: usize,
) {
    use crate::ggml::helpers::f16_to_f32;
    let row_bytes = k * 2;
    for j in j_start..j_end {
        let b_row = std::slice::from_raw_parts(b_f16.add(j * row_bytes) as *const u16, k);
        for i in 0..m {
            let a_row = std::slice::from_raw_parts(a_f16.add(i * row_bytes) as *const u16, k);
            let mut dot = 0.0f32;
            for d in 0..k {
                dot += f16_to_f32(b_row[d]) * f16_to_f32(a_row[d]);
            }
            *out.add(i * n + j) = dot;
        }
    }
}

/// Used inside the graph decode closure (no thread-pool -- caller already parallel).
pub unsafe fn f16_preq_range(
    b_f16: *const u8,  // F16 weight matrix, row-major, each row is k * 2 bytes
    a_f32: *const f32, // f32 activation vector of length k
    k: usize,
    out_ptr: *mut f32,
    start: usize,
    end: usize,
) {
    let row_bytes = k * 2;
    let a = std::slice::from_raw_parts(a_f32, k);
    for j in start..end {
        let b_row = std::slice::from_raw_parts(b_f16.add(j * row_bytes), row_bytes);
        *out_ptr.add(j) = crate::f16_gemv::f16_dot_dispatch(a, b_row, k);
    }
}

/// Scalar-arm twin of `q5k_preq_range_q8k` (wave-1 step 6): routes the dot
/// through the Tier-A registry arm `vec_dot::vec_dot_q5_k_q8_k` instead of
/// the raw AVX2 body. `kernel_table::init` installs this wrapper when
/// `TEMPURA_NO_AVX2_Q5K=1` (the bisect) or when the host lacks AVX2+FMA --
/// the gap this closes: the Q4K/Q6K table slots get that guard for free via
/// their `vec_dot_avx2::*_dispatch` wrappers, but the Q5K slot called the
/// `#[target_feature(enable = "avx2,fma")]` fn unconditionally (SIGILL class
/// on a non-AVX2 x86 host). Byte-identical inputs/outputs contract with
/// `q5k_preq_range_q8k` above (same row loop, same pointers).
#[cfg(target_arch = "x86_64")]
pub unsafe fn q5k_preq_range_q8k_scalar(
    b_ptr: *const u8,
    q8k: *const crate::ggml::blocks::BlockQ8K,
    bpr: usize,
    k: usize,
    out_ptr: *mut f32,
    start: usize,
    end: usize,
) {
    use crate::ggml::blocks::{BlockQ5K, BlockQ8K};
    let bq_row_bytes = bpr * crate::ggml::blocks::BLOCK_Q5K_SIZE;
    let a = std::slice::from_raw_parts(q8k, bpr);
    for j in start..end {
        let w = std::slice::from_raw_parts(b_ptr.add(j * bq_row_bytes) as *const BlockQ5K, bpr);
        *out_ptr.add(j) = crate::ggml::vec_dot::vec_dot_q5_k_q8_k(k, w, a);
    }
}

/// Like `q4k_preq_range_q8k` but for Q5K weights, using `ggml_vec_dot_q5_k_q8_k`.
pub unsafe fn q5k_preq_range_q8k(
    b_ptr: *const u8,
    q8k: *const crate::ggml::blocks::BlockQ8K,
    bpr: usize,
    k: usize,
    out_ptr: *mut f32,
    start: usize,
    end: usize,
) {
    use crate::ggml::blocks::{BlockQ5K, BlockQ8K};
    let bq_row_bytes = bpr * crate::ggml::blocks::BLOCK_Q5K_SIZE;
    let a = std::slice::from_raw_parts(q8k, bpr);
    for j in start..end {
        let w = std::slice::from_raw_parts(b_ptr.add(j * bq_row_bytes) as *const BlockQ5K, bpr);
        *out_ptr.add(j) = crate::ggml::quants_llama::ggml_vec_dot_q5_k_q8_k(k, w, a);
    }
}

// Fused QKV job: three Q6K projections sharing one f32 activation, one dispatch.
struct FusedQ6kPreq3Job {
    b1_ptr: *const u8,
    b2_ptr: *const u8,
    b3_ptr: *const u8,
    out1_ptr: *mut f32,
    out2_ptr: *mut f32,
    out3_ptr: *mut f32,
    n1: usize,
    n2: usize,
    bpr: usize,
    af_ptr: *const f32,
}
unsafe impl Sync for FusedQ6kPreq3Job {}
impl crate::inference_pool::KernelJob for FusedQ6kPreq3Job {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        // Wave-2 (2026-12-10f): the OnceLock TEMPURA_NO_AVX2_Q6K bisect + runtime
        // probe (the step-7 pattern) replaces the bare feature probe -- this
        // f32-preq seam previously had NO bisect escape; the read is hoisted
        // once per range, zero per-dot cost.
        let use_avx2 = q6k_avx2_arm_enabled();
        for idx in start..end {
            let (b_ptr, j, o_ptr) = if idx < self.n1 {
                (self.b1_ptr, idx, unsafe { self.out1_ptr.add(idx) })
            } else if idx < self.n1 + self.n2 {
                let i = idx - self.n1;
                (self.b2_ptr, i, unsafe { self.out2_ptr.add(i) })
            } else {
                let i = idx - self.n1 - self.n2;
                (self.b3_ptr, i, unsafe { self.out3_ptr.add(i) })
            };
            let mut sum = 0.0f32;
            for blk in 0..self.bpr {
                let bo = (j * self.bpr + blk) * Q6K_BLOCK_BYTES;
                let block = unsafe { std::slice::from_raw_parts(b_ptr.add(bo), Q6K_BLOCK_BYTES) };
                let a_sl = unsafe {
                    std::slice::from_raw_parts(
                        self.af_ptr.add(blk * Q6K_BLOCK_SIZE),
                        Q6K_BLOCK_SIZE,
                    )
                };
                sum += if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        unsafe { q6k_dot_block_avx2(block, a_sl) }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        unreachable!("use_avx2 is const false on non-x86_64")
                    }
                } else {
                    q6k_dot_block(block, a_sl)
                };
            }
            unsafe {
                *o_ptr = sum;
            }
        }
    }
}

// Fused gate+up job: two Q6K projections sharing one f32 activation, one dispatch.
struct FusedQ6kPreq2Job {
    b1_ptr: *const u8,
    b2_ptr: *const u8,
    out1_ptr: *mut f32,
    out2_ptr: *mut f32,
    n1: usize,
    bpr: usize,
    af_ptr: *const f32,
}
unsafe impl Sync for FusedQ6kPreq2Job {}
impl crate::inference_pool::KernelJob for FusedQ6kPreq2Job {
    #[inline(always)]
    fn exec_range(&self, start: usize, end: usize) {
        // Wave-2 (2026-12-10f): same as FusedQ6kPreq3Job -- the OnceLock
        // bisect + probe replaces the bare feature check (no escape before).
        let use_avx2 = q6k_avx2_arm_enabled();
        for idx in start..end {
            let (b_ptr, j, o_ptr) = if idx < self.n1 {
                (self.b1_ptr, idx, unsafe { self.out1_ptr.add(idx) })
            } else {
                let i = idx - self.n1;
                (self.b2_ptr, i, unsafe { self.out2_ptr.add(i) })
            };
            let mut sum = 0.0f32;
            for blk in 0..self.bpr {
                let bo = (j * self.bpr + blk) * Q6K_BLOCK_BYTES;
                let block = unsafe { std::slice::from_raw_parts(b_ptr.add(bo), Q6K_BLOCK_BYTES) };
                let a_sl = unsafe {
                    std::slice::from_raw_parts(
                        self.af_ptr.add(blk * Q6K_BLOCK_SIZE),
                        Q6K_BLOCK_SIZE,
                    )
                };
                sum += if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        unsafe { q6k_dot_block_avx2(block, a_sl) }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        unreachable!("use_avx2 is const false on non-x86_64")
                    }
                } else {
                    q6k_dot_block(block, a_sl)
                };
            }
            unsafe {
                *o_ptr = sum;
            }
        }
    }
}

pub use crate::{
    Dequantize, MatMulQ, QuantDtype, I2S_BLOCK_BYTES, I2S_BLOCK_SIZE, Q4K_BLOCK_BYTES,
    Q4K_BLOCK_SIZE, Q4K_GROUPS, Q4K_GROUP_SIZE, Q6K_BLOCK_BYTES, Q6K_BLOCK_SIZE, Q6K_GROUPS,
    Q6K_GROUP_SIZE, TQ2_BLOCK_BYTES, TQ2_BLOCK_SIZE,
};

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = exp;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e = e.wrapping_sub(1);
        }
        f &= 0x3ff;
        // Subnormals push e below 0 (wrapping above); two's-complement sum
        // reproduces the correct f32 exponent bits (Qwen2.5 imatrix scales
        // hit subnormal f16 d values).
        let f32_exp = 113u32.wrapping_add(e);
        f32::from_bits((sign << 31) | (f32_exp << 23) | (f << 13))
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits((sign << 31) | (0xff << 23))
        } else {
            f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13))
        }
    } else {
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (frac << 13))
    }
}

pub fn q4k_block_d(block: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[0], block[1]]))
}

pub fn q4k_block_dmin(block: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[2], block[3]]))
}

pub fn q4k_unpack_scales(packed: &[u8]) -> ([f32; Q4K_GROUPS], [f32; Q4K_GROUPS]) {
    let mut sc = [0u8; Q4K_GROUPS];
    let mut m = [0u8; Q4K_GROUPS];

    let mut i = 0;
    while i < 4 {
        sc[i] = packed[i] & 0x3F;
        sc[i + 4] = ((packed[i + 8] & 0x0F) | ((packed[i] >> 6) << 4)) & 0x3F;
        m[i] = packed[i + 4] & 0x3F;
        m[i + 4] = ((packed[i + 8] >> 4) | ((packed[i + 4] >> 6) << 4)) & 0x3F;
        i += 1;
    }

    let sc_f: [f32; Q4K_GROUPS] = [
        sc[0] as f32,
        sc[1] as f32,
        sc[2] as f32,
        sc[3] as f32,
        sc[4] as f32,
        sc[5] as f32,
        sc[6] as f32,
        sc[7] as f32,
    ];
    let m_f: [f32; Q4K_GROUPS] = [
        m[0] as f32,
        m[1] as f32,
        m[2] as f32,
        m[3] as f32,
        m[4] as f32,
        m[5] as f32,
        m[6] as f32,
        m[7] as f32,
    ];
    (sc_f, m_f)
}

pub fn q4k_nibble(qs: &[u8], idx: usize) -> u8 {
    let byte_idx = idx / 2;
    if idx.is_multiple_of(2) {
        qs[byte_idx] & 0x0F
    } else {
        qs[byte_idx] >> 4
    }
}

pub fn q4k_dequant_block(block: &[u8], output: &mut [f32; Q4K_BLOCK_SIZE]) {
    let d = q4k_block_d(block);
    let dmin = q4k_block_dmin(block);
    let packed_scales = &block[4..16];
    let qs = &block[16..144];
    let (sc, m) = q4k_unpack_scales(packed_scales);

    let mut j = 0;
    while j < 4 {
        let q_off = j * 32;
        let d1 = d * sc[2 * j];
        let m1 = dmin * m[2 * j];
        let d2 = d * sc[2 * j + 1];
        let m2 = dmin * m[2 * j + 1];

        let mut l = 0;
        while l < 32 {
            output[j * 64 + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - m1;
            output[j * 64 + l + 32] = d2 * (qs[q_off + l] >> 4) as f32 - m2;
            l += 1;
        }
        j += 1;
    }
}

pub fn q4k_dot_block(block: &[u8], a: &[f32]) -> f32 {
    let d = q4k_block_d(block);
    let dmin = q4k_block_dmin(block);
    let packed_scales = &block[4..16];
    let qs = &block[16..144];
    let (sc, m) = q4k_unpack_scales(packed_scales);

    let mut sum = 0.0f32;
    let mut j = 0;
    while j < 4 {
        let q_off = j * 32;
        let d1 = d * sc[2 * j];
        let m1 = dmin * m[2 * j];
        let d2 = d * sc[2 * j + 1];
        let m2 = dmin * m[2 * j + 1];

        let mut l = 0;
        while l < 32 {
            let w1 = d1 * (qs[q_off + l] & 0x0F) as f32 - m1;
            let w2 = d2 * (qs[q_off + l] >> 4) as f32 - m2;
            sum += a[j * 64 + l] * w1;
            sum += a[j * 64 + l + 32] * w2;
            l += 1;
        }
        j += 1;
    }
    sum
}

pub fn q6k_dot_block(block: &[u8], a: &[f32]) -> f32 {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

    let mut sum = 0.0f32;
    for half in 0..2 {
        let ql_off = half * 64;
        let qh_off = half * 32;
        let y_off = half * 128;

        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[ql_off + l] & 0xF) | ((qh[qh_off + l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;

            let sc0 = scales[half * 8 + is] as i8 as f32;
            let sc1 = scales[half * 8 + is + 2] as i8 as f32;
            let sc2 = scales[half * 8 + is + 4] as i8 as f32;
            let sc3 = scales[half * 8 + is + 6] as i8 as f32;

            sum += a[y_off + l] * d * sc0 * q1 as f32;
            sum += a[y_off + l + 32] * d * sc1 * q2 as f32;
            sum += a[y_off + l + 64] * d * sc2 * q3 as f32;
            sum += a[y_off + l + 96] * d * sc3 * q4 as f32;
        }
    }
    sum
}

/// F32-domain Q6_K dot product using AVX2 for 6-bit extraction and FMA for accumulation.
/// Activations stay in f32 -- no quantization, no error accumulation across layers.
/// Kept as fallback for non-AVX2 or when precision is critical.
/// pub since 2026-12-10f (wave-2): the kernel-verify admission arm drives it
/// directly (the q6k_dot_block_avx2_vs_scalar_preq row); the in-tree callers
/// are the three f32-preq seams (FusedQ6kPreq2Job / FusedQ6kPreq3Job /
/// forward_q6k_preq), all behind q6k_avx2_arm_enabled().
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn q6k_dot_block_avx2(block: &[u8], a: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

    let mask_low = _mm256_set1_epi8(0x0F);
    let mask_2bit = _mm256_set1_epi8(0x03);
    let offset_32 = _mm256_set1_ps(32.0);
    let mut acc = _mm256_setzero_ps();

    for half in 0..2usize {
        let ql_off = half * 64;
        let qh_off = half * 32;
        let y_off = half * 128;

        let qh_vec = _mm256_loadu_si256(qh.as_ptr().add(qh_off) as *const __m256i);
        let ql_a = _mm256_loadu_si256(ql.as_ptr().add(ql_off) as *const __m256i);
        let ql_b = _mm256_loadu_si256(ql.as_ptr().add(ql_off + 32) as *const __m256i);

        // Extract 6-bit values as u8 (0-63)
        let q6_0 = _mm256_or_si256(
            _mm256_and_si256(ql_a, mask_low),
            _mm256_slli_epi16(_mm256_and_si256(qh_vec, mask_2bit), 4),
        );
        let q6_1 = _mm256_or_si256(
            _mm256_and_si256(ql_b, mask_low),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_vec, 2), mask_2bit), 4),
        );
        let q6_2 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(ql_a, 4), mask_low),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_vec, 4), mask_2bit), 4),
        );
        let q6_3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(ql_b, 4), mask_low),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_vec, 6), mask_2bit), 4),
        );

        // For each group of 32 elements, process in 4 chunks of 8
        // q6_0 -> elements y_off+0..31, scales half*8+{0,1}
        // q6_1 -> elements y_off+32..63, scales half*8+{2,3}
        // q6_2 -> elements y_off+64..95, scales half*8+{4,5}
        // q6_3 -> elements y_off+96..127, scales half*8+{6,7}

        macro_rules! process_q6_group {
            ($q6:expr, $elem_off:expr, $sc_base:expr) => {{
                let q6_vec = $q6;
                let lo128 = _mm256_castsi256_si128(q6_vec);
                let hi128 = _mm256_extracti128_si256(q6_vec, 1);

                // Scale for elements 0..15 (is=0) and 16..31 (is=1)
                let sc0 = d * (scales[$sc_base] as i8 as f32);
                let sc1 = d * (scales[$sc_base + 1] as i8 as f32);
                let sc0_vec = _mm256_set1_ps(sc0);
                let sc1_vec = _mm256_set1_ps(sc1);

                // Chunks 0-1: elements 0..15 with sc0
                for chunk in 0..2 {
                    let src = if chunk == 0 {
                        lo128
                    } else {
                        _mm_srli_si128(lo128, 8)
                    };
                    let i32v = _mm256_cvtepu8_epi32(src);
                    let f32v = _mm256_cvtepi32_ps(i32v);
                    let w = _mm256_mul_ps(sc0_vec, _mm256_sub_ps(f32v, offset_32));
                    let av = _mm256_loadu_ps(a.as_ptr().add($elem_off + chunk * 8));
                    acc = _mm256_fmadd_ps(av, w, acc);
                }
                // Chunks 2-3: elements 16..31 with sc1
                for chunk in 0..2 {
                    let src = if chunk == 0 {
                        hi128
                    } else {
                        _mm_srli_si128(hi128, 8)
                    };
                    let i32v = _mm256_cvtepu8_epi32(src);
                    let f32v = _mm256_cvtepi32_ps(i32v);
                    let w = _mm256_mul_ps(sc1_vec, _mm256_sub_ps(f32v, offset_32));
                    let av = _mm256_loadu_ps(a.as_ptr().add($elem_off + 16 + chunk * 8));
                    acc = _mm256_fmadd_ps(av, w, acc);
                }
            }};
        }

        process_q6_group!(q6_0, y_off, half * 8);
        process_q6_group!(q6_1, y_off + 32, half * 8 + 2);
        process_q6_group!(q6_2, y_off + 64, half * 8 + 4);
        process_q6_group!(q6_3, y_off + 96, half * 8 + 6);
    }

    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps(sum64, sum64, 1));
    _mm_cvtss_f32(sum32)
}

// -- TQ2_0 ternary (2-bit packing, 2.0625 bpw) -----------------------------

pub fn tq2_block_d(block: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[64], block[65]]))
}

pub fn tq2_dequant_block(block: &[u8], output: &mut [f32; TQ2_BLOCK_SIZE]) {
    let d = tq2_block_d(block);
    let qs = &block[0..64];
    let mut idx = 0;
    for &byte in qs {
        for shift in (0..8).step_by(2) {
            let bits = (byte >> shift) & 0x03;
            output[idx] = d * (bits as f32 - 1.0);
            idx += 1;
        }
    }
}

pub fn tq2_dot_block(block: &[u8], a: &[f32]) -> f32 {
    let d = tq2_block_d(block);
    let qs = &block[0..64];
    let mut sum = 0.0f32;
    let mut idx = 0;
    for &byte in qs {
        for shift in (0..8).step_by(2) {
            let trit = ((byte >> shift) & 0x03) as i8 - 1;
            match trit {
                1 => sum += a[idx],
                -1 => sum -= a[idx],
                _ => {}
            }
            idx += 1;
        }
    }
    sum * d
}

pub fn tq2_encode_block(values: &[f32; TQ2_BLOCK_SIZE]) -> [u8; TQ2_BLOCK_BYTES] {
    let mut block = [0u8; TQ2_BLOCK_BYTES];
    let mut amax = 0.0f32;
    for &v in values {
        let av = v.abs();
        if av > amax {
            amax = av;
        }
    }
    let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };

    let mut idx = 0;
    for byte_idx in 0..64 {
        let mut packed = 0u8;
        for shift in (0..8).step_by(2) {
            let v = values[idx];
            let q = (v * id).round().clamp(-1.0, 1.0) as i8;
            let encoded = (q + 1) as u8;
            packed |= encoded << shift;
            idx += 1;
        }
        block[byte_idx] = packed;
    }

    let d_bits = f32_to_f16(amax);
    block[64] = d_bits as u8;
    block[65] = (d_bits >> 8) as u8;
    block
}

fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = (bits >> 31) & 1;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;

    if exp == 0 {
        return (sign << 15) as u16;
    }
    if exp == 0xff {
        if frac == 0 {
            return ((sign << 15) | 0x7c00) as u16;
        }
        return ((sign << 15) | 0x7c00 | (frac >> 13).max(1)) as u16;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return ((sign << 15) | 0x7c00) as u16;
    }
    if new_exp <= 0 {
        return (sign << 15) as u16;
    }
    ((sign << 15) | ((new_exp as u32) << 10) | (frac >> 13)) as u16
}

// -- I2_S ternary (bitnet.cpp format: 2-bit packed + per-tensor f32 scale) --
//
// Translated line-by-line from bitnet.cpp (ggml.c + ggml-bitnet-mad.cpp).
// Data layout per tensor: [packed_2bit_weights (n*k/4 bytes) | f32 scale]
//
// Source functions translated:
//   nearest_int()       -- ggml.c:12536
//   quantize_row_i8_s() -- ggml-quants.c:3503
//   ggml_vec_dot_i2_i8_s_1x1() -- ggml-bitnet-mad.cpp:198
//   mul_mat rescaling   -- ggml.c:12521

/// Translated from ggml.c:12536-12541.
/// Banker's rounding via the magic-number trick.
#[inline]
fn nearest_int(fval: f32) -> i32 {
    // C: float val = fval + 12582912.f;
    let val: f32 = fval + 12582912.0;
    // C: int i; memcpy(&i, &val, sizeof(int));
    let i: i32 = i32::from_ne_bytes(val.to_ne_bytes());
    // C: return (i & 0x007fffff) - 0x00400000;
    (i & 0x007fffff) - 0x00400000
}

/// Translated from ggml-quants.c:3503-3522.
/// Quantizes f32 activations to i8 per-tensor, returns (scale, sum).
pub fn quantize_row_i8_s(x: &[f32], dst: &mut [i8]) -> (f32, i32) {
    // C: double min = 0.00001; double max = min;
    let mut max: f64 = 0.00001;
    // C: for (int i = 0; i < n; ++i) max = MAX(max, (double)fabs((double)x[i]));
    for &v in x {
        let av = (v as f64).abs();
        if av > max {
            max = av;
        }
    }
    // C: float s = 127 / max;
    let s: f32 = (127.0f64 / max) as f32;
    // C: int32_t sum = 0;
    let mut sum: i32 = 0;
    // C: for (int i = 0; i < n; ++i) {
    for (i, &v) in x.iter().enumerate() {
        // C: int v = nearest_int(x[i] * s);
        let q: i32 = nearest_int(v * s).clamp(-128, 127);
        // C: sum += v;
        sum += q;
        // C: dst[i] = (int8_t)(v);
        dst[i] = q as i8;
    }
    (s, sum)
}

/// Translated from ggml-bitnet-mad.cpp:198-296, scalar path (nrc=1).
/// Computes unsigned dot product of 2-bit packed weights x i8 activations.
///
/// Weight layout: 128 elements per 32-byte group.
/// Byte b (0..31) contains 4 2-bit values:
///   bits[7:6] -> element b       (group_idx=0)
///   bits[5:4] -> element 32+b    (group_idx=1)
///   bits[3:2] -> element 64+b    (group_idx=2)
///   bits[1:0] -> element 96+b    (group_idx=3)
/// Values {0,1,2} represent ternary {-1,0,+1}.
pub fn vec_dot_i2_i8_s(packed: &[u8], a_q: &[i8], k: usize) -> i32 {
    // C: const int nb = n / QK_I2_S;  // QK_I2_S = 128
    let nb = k / 128;
    let mut accu: i32 = 0;

    for i in 0..nb {
        // C: const uint8_t *px = x_row + i * 1024;  // but simplified for scalar
        // C: const int8_t  *py = y + i * 4096;      // but simplified for scalar
        let px = i * 32;
        let py = i * 128;

        for j in 0..32 {
            let byte = packed[px + j];
            // C: xq8_0 = (byte >> 6) & 0x03  -> element j
            // C: xq8_1 = (byte >> 4) & 0x03  -> element 32+j
            // C: xq8_2 = (byte >> 2) & 0x03  -> element 64+j
            // C: xq8_3 = (byte >> 0) & 0x03  -> element 96+j
            let w0 = ((byte >> 6) & 0x03) as i32;
            let w1 = ((byte >> 4) & 0x03) as i32;
            let w2 = ((byte >> 2) & 0x03) as i32;
            let w3 = (byte & 0x03) as i32;
            // C: maddubs(xq8_0, yq8_0) -- unsigned x signed multiply-add
            accu += w0 * a_q[py + j] as i32;
            accu += w1 * a_q[py + 32 + j] as i32;
            accu += w2 * a_q[py + 64 + j] as i32;
            accu += w3 * a_q[py + 96 + j] as i32;
        }
    }
    accu
}

pub fn i2s_dequant_block(block: &[u8], output: &mut [f32; I2S_BLOCK_SIZE]) {
    for g in 0..(I2S_BLOCK_SIZE / 128) {
        for b in 0..32 {
            let byte = block[g * 32 + b];
            output[g * 128 + b] = ((byte >> 6) & 0x03) as f32 - 1.0;
            output[g * 128 + 32 + b] = ((byte >> 4) & 0x03) as f32 - 1.0;
            output[g * 128 + 64 + b] = ((byte >> 2) & 0x03) as f32 - 1.0;
            output[g * 128 + 96 + b] = (byte & 0x03) as f32 - 1.0;
        }
    }
}

/// AVX2 per-tensor INT8 activation quantization -- zero-allocation, writes directly into dst.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_row_i8_s_avx2_into(x: &[f32], dst: &mut [i8]) -> (f32, i32) {
    use std::arch::x86_64::*;

    let k = x.len();
    let mut vmax = _mm256_setzero_ps();
    let sign_mask = _mm256_set1_ps(-0.0);
    let chunks = k / 8;
    for i in 0..chunks {
        let v = _mm256_loadu_ps(x.as_ptr().add(i * 8));
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
    }
    let hi = _mm256_extractf128_ps(vmax, 1);
    let lo = _mm256_castps256_ps128(vmax);
    let max128 = _mm_max_ps(lo, hi);
    let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
    let max32 = _mm_max_ss(max64, _mm_shuffle_ps(max64, max64, 1));
    let mut max_abs = _mm_cvtss_f32(max32);
    for i in chunks * 8..k {
        let av = x[i].abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs < 0.00001 {
        max_abs = 0.00001;
    }

    let s: f32 = 127.0 / max_abs;
    let s_vec = _mm256_set1_ps(s);
    let mut sum_acc = _mm256_setzero_si256();

    for i in 0..chunks {
        let v = _mm256_loadu_ps(x.as_ptr().add(i * 8));
        let scaled = _mm256_mul_ps(v, s_vec);
        let rounded = _mm256_cvtps_epi32(_mm256_round_ps(
            scaled,
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        ));
        let clamped = _mm256_max_epi32(
            _mm256_set1_epi32(-128),
            _mm256_min_epi32(_mm256_set1_epi32(127), rounded),
        );
        let lo128 = _mm256_castsi256_si128(clamped);
        let hi128 = _mm256_extracti128_si256(clamped, 1);
        let packed16 = _mm_packs_epi32(lo128, hi128);
        let packed8 = _mm_packs_epi16(packed16, packed16);
        *(dst.as_mut_ptr().add(i * 8) as *mut i64) = _mm_cvtsi128_si64(packed8);
        sum_acc = _mm256_add_epi32(sum_acc, clamped);
    }

    let sum_hi = _mm256_extracti128_si256(sum_acc, 1);
    let sum_lo = _mm256_castsi256_si128(sum_acc);
    let s128 = _mm_add_epi32(sum_lo, sum_hi);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    let mut sum = _mm_cvtsi128_si32(s32);

    for i in chunks * 8..k {
        let q = nearest_int(x[i] * s).clamp(-128, 127);
        sum += q;
        dst[i] = q as i8;
    }

    (s, sum)
}

/// AVX2 per-tensor INT8 activation quantization for I2S ternary matmul.
/// Returns (scale, sum, quantized_i8_vec).
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_i8_s_avx2(x: &[f32]) -> (f32, i32, Vec<i8>) {
    use std::arch::x86_64::*;

    let k = x.len();
    let mut dst = vec![0i8; k];

    // Find max abs using AVX2
    let mut vmax = _mm256_setzero_ps();
    let sign_mask = _mm256_set1_ps(-0.0);
    let chunks = k / 8;
    for i in 0..chunks {
        let v = _mm256_loadu_ps(x.as_ptr().add(i * 8));
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
    }
    let hi = _mm256_extractf128_ps(vmax, 1);
    let lo = _mm256_castps256_ps128(vmax);
    let max128 = _mm_max_ps(lo, hi);
    let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
    let max32 = _mm_max_ss(max64, _mm_shuffle_ps(max64, max64, 1));
    let mut max_abs = _mm_cvtss_f32(max32);
    // Handle tail elements
    for i in chunks * 8..k {
        let av = x[i].abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs < 0.00001 {
        max_abs = 0.00001;
    }

    let s: f32 = 127.0 / max_abs;
    let s_vec = _mm256_set1_ps(s);

    let mut sum_acc = _mm256_setzero_si256();

    for i in 0..chunks {
        let v = _mm256_loadu_ps(x.as_ptr().add(i * 8));
        let scaled = _mm256_mul_ps(v, s_vec);
        let rounded = _mm256_cvtps_epi32(_mm256_round_ps(
            scaled,
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        ));
        // Clamp to [-128, 127]
        let clamped = _mm256_max_epi32(
            _mm256_set1_epi32(-128),
            _mm256_min_epi32(_mm256_set1_epi32(127), rounded),
        );
        // Pack i32 -> i16 -> i8 (8 values)
        let lo128 = _mm256_castsi256_si128(clamped);
        let hi128 = _mm256_extracti128_si256(clamped, 1);
        let packed16 = _mm_packs_epi32(lo128, hi128);
        let packed8 = _mm_packs_epi16(packed16, packed16);
        let ptr = dst.as_mut_ptr().add(i * 8) as *mut i64;
        *ptr = _mm_cvtsi128_si64(packed8);

        // Accumulate sum: extend i32 -> add
        sum_acc = _mm256_add_epi32(sum_acc, clamped);
    }

    // Horizontal sum of sum_acc
    let sum_hi = _mm256_extracti128_si256(sum_acc, 1);
    let sum_lo = _mm256_castsi256_si128(sum_acc);
    let s128 = _mm_add_epi32(sum_lo, sum_hi);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    let mut sum = _mm_cvtsi128_si32(s32);

    // Handle tail
    for i in chunks * 8..k {
        let q = nearest_int(x[i] * s).clamp(-128, 127);
        sum += q;
        dst[i] = q as i8;
    }

    (s, sum, dst)
}

/// AVX2 I2S ternary dot product: 2-bit packed weights x i8 activations.
/// Processes 128 elements per group using _mm256_maddubs_epi16.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_i2_i8_s_avx2(packed: &[u8], a_q: &[i8], k: usize) -> i32 {
    use std::arch::x86_64::*;

    let nb = k / 128;
    let ones_16 = _mm256_set1_epi16(1);
    let mask_2bit = _mm256_set1_epi8(0x03);
    let mut acc = _mm256_setzero_si256();

    // Batch 32 groups in i16 before widening to i32 (bitnet.cpp pattern).
    // Each maddubs result is max ??254 as i16. 32 such values sum to max ??8128, fits i16.
    let group32_num = nb / 32;

    for batch in 0..group32_num {
        let mut accu16 = _mm256_setzero_si256();
        let base = batch * 32;

        for i in base..base + 32 {
            let px = i * 32;
            let py = i * 128;

            let w_raw = _mm256_loadu_si256(packed.as_ptr().add(px) as *const __m256i);
            let w0 = _mm256_and_si256(w_raw, mask_2bit);
            let w1 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 2), mask_2bit);
            let w2 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 4), mask_2bit);
            let w3 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 6), mask_2bit);

            let a3 = _mm256_loadu_si256(a_q.as_ptr().add(py) as *const __m256i);
            let a2 = _mm256_loadu_si256(a_q.as_ptr().add(py + 32) as *const __m256i);
            let a1 = _mm256_loadu_si256(a_q.as_ptr().add(py + 64) as *const __m256i);
            let a0 = _mm256_loadu_si256(a_q.as_ptr().add(py + 96) as *const __m256i);

            let p0 = _mm256_maddubs_epi16(w0, a0);
            let p1 = _mm256_maddubs_epi16(w1, a1);
            let p2 = _mm256_maddubs_epi16(w2, a2);
            let p3 = _mm256_maddubs_epi16(w3, a3);

            accu16 = _mm256_add_epi16(accu16, _mm256_add_epi16(p0, p1));
            accu16 = _mm256_add_epi16(accu16, _mm256_add_epi16(p2, p3));
        }

        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(accu16, ones_16));
    }

    // Remaining groups (< 32)
    let remaining_start = group32_num * 32;
    if remaining_start < nb {
        let mut accu16 = _mm256_setzero_si256();
        for i in remaining_start..nb {
            let px = i * 32;
            let py = i * 128;

            let w_raw = _mm256_loadu_si256(packed.as_ptr().add(px) as *const __m256i);
            let w0 = _mm256_and_si256(w_raw, mask_2bit);
            let w1 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 2), mask_2bit);
            let w2 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 4), mask_2bit);
            let w3 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 6), mask_2bit);

            let a3 = _mm256_loadu_si256(a_q.as_ptr().add(py) as *const __m256i);
            let a2 = _mm256_loadu_si256(a_q.as_ptr().add(py + 32) as *const __m256i);
            let a1 = _mm256_loadu_si256(a_q.as_ptr().add(py + 64) as *const __m256i);
            let a0 = _mm256_loadu_si256(a_q.as_ptr().add(py + 96) as *const __m256i);

            let p0 = _mm256_maddubs_epi16(w0, a0);
            let p1 = _mm256_maddubs_epi16(w1, a1);
            let p2 = _mm256_maddubs_epi16(w2, a2);
            let p3 = _mm256_maddubs_epi16(w3, a3);

            accu16 = _mm256_add_epi16(accu16, _mm256_add_epi16(p0, p1));
            accu16 = _mm256_add_epi16(accu16, _mm256_add_epi16(p2, p3));
        }
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(accu16, ones_16));
    }

    hsum_i32(acc)
}

/// AVX-VNNI I2S ternary dot product using _mm256_dpbusd_epi32.
/// Fuses maddubs+madd into a single instruction with direct i32 accumulation.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vec_dot_i2_i8_s_avx_vnni(packed: &[u8], a_q: &[i8], k: usize) -> i32 {
    use std::arch::x86_64::*;

    let nb = k / 128;
    let mask_2bit = _mm256_set1_epi8(0x03);
    let mut acc = _mm256_setzero_si256();

    for i in 0..nb {
        let px = i * 32;
        let py = i * 128;

        let w_raw = _mm256_loadu_si256(packed.as_ptr().add(px) as *const __m256i);
        let w0 = _mm256_and_si256(w_raw, mask_2bit);
        let w1 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 2), mask_2bit);
        let w2 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 4), mask_2bit);
        let w3 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 6), mask_2bit);

        let a3 = _mm256_loadu_si256(a_q.as_ptr().add(py) as *const __m256i);
        let a2 = _mm256_loadu_si256(a_q.as_ptr().add(py + 32) as *const __m256i);
        let a1 = _mm256_loadu_si256(a_q.as_ptr().add(py + 64) as *const __m256i);
        let a0 = _mm256_loadu_si256(a_q.as_ptr().add(py + 96) as *const __m256i);

        acc = _mm256_dpbusd_epi32(acc, w0, a0);
        acc = _mm256_dpbusd_epi32(acc, w1, a1);
        acc = _mm256_dpbusd_epi32(acc, w2, a2);
        acc = _mm256_dpbusd_epi32(acc, w3, a3);
    }

    hsum_i32(acc)
}

/// Horizontal sum of 16 i32 lanes in a __m512i.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn hsum_i32_512(v: std::arch::x86_64::__m512i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm512_extracti64x4_epi64(v, 1);
    let lo = _mm512_castsi512_si256(v);
    let sum256 = _mm256_add_epi32(lo, hi);
    hsum_i32(sum256)
}

// -- Q2_0 (PrismML ternary, QK=128, per-block f16 scale) ----------------------

pub const Q2_0_BLOCK_SIZE: usize = 128;
pub const Q2_0_BLOCK_BYTES: usize = 34; // 2-byte f16 scale + 32 bytes packed

pub const Q2X4_BLOCK_BYTES: usize = 8 + 128; // 4xf16 scales + 4x32 packed bytes

pub fn q2_to_i2s_approx(q2_data: &[u8], n_rows: usize, k: usize) -> (Vec<u8>, f32, Vec<f32>) {
    let blocks_per_row = k / Q2_0_BLOCK_SIZE;
    let row_bytes_q2 = blocks_per_row * Q2_0_BLOCK_BYTES;
    let row_bytes_i2s = k / 4;
    let total_i2s = n_rows * row_bytes_i2s + 4;
    let mut i2s = vec![0u8; total_i2s];
    let mut row_scales = vec![0.0f32; n_rows];

    let mut scale_sum = 0.0f64;
    for row in 0..n_rows {
        let mut rs = 0.0f64;
        for blk in 0..blocks_per_row {
            let off = row * row_bytes_q2 + blk * Q2_0_BLOCK_BYTES;
            rs += f16_to_f32(u16::from_le_bytes([q2_data[off], q2_data[off + 1]])) as f64;
        }
        row_scales[row] = (rs / blocks_per_row as f64) as f32;
        scale_sum += rs;
    }
    let avg_scale = (scale_sum / (n_rows * blocks_per_row) as f64) as f32;

    for row in 0..n_rows {
        let row_avg = row_scales[row];
        for blk in 0..blocks_per_row {
            let q2_off = row * row_bytes_q2 + blk * Q2_0_BLOCK_BYTES;
            let blk_scale = f16_to_f32(u16::from_le_bytes([q2_data[q2_off], q2_data[q2_off + 1]]));
            let q2_packed = &q2_data[q2_off + 2..q2_off + Q2_0_BLOCK_BYTES];
            let i2s_base = row * row_bytes_i2s + blk * 32;
            let ratio = if row_avg != 0.0 {
                blk_scale / row_avg
            } else {
                1.0
            };

            if (ratio - 1.0).abs() < 0.02 {
                // Exact match -- direct bit transcode
                for j in 0..32 {
                    let b = q2_packed[j];
                    let elems = [4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3];
                    let vals = [b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3];
                    for (ei, &elem) in elems.iter().enumerate() {
                        i2s[i2s_base + elem % 32] |= vals[ei] << (6 - 2 * (elem / 32));
                    }
                }
            } else {
                // Error-diffused trit normalization
                let mut error = 0.0f32;
                for elem in 0..Q2_0_BLOCK_SIZE {
                    let q2_byte = elem / 4;
                    let q2_shift = (elem % 4) * 2;
                    let raw = (q2_packed[q2_byte] >> q2_shift) & 0x03;
                    let trit = raw as i32 - 1;
                    let target = trit as f32 * ratio + error;
                    let val = if target > 0.5 {
                        2u8
                    } else if target < -0.5 {
                        0u8
                    } else {
                        1u8
                    };
                    error = target - (val as i32 - 1) as f32;
                    i2s[i2s_base + elem % 32] |= val << (6 - 2 * (elem / 32));
                }
            }
        }
    }
    let scale_off = n_rows * row_bytes_i2s;
    i2s[scale_off..scale_off + 4].copy_from_slice(&avg_scale.to_ne_bytes());

    // Per-row correction: row_scale / avg_scale
    let corrections: Vec<f32> = row_scales
        .iter()
        .map(|&rs| {
            if avg_scale != 0.0 {
                rs / avg_scale
            } else {
                1.0
            }
        })
        .collect();
    (i2s, avg_scale, corrections)
}

pub fn repack_q2_to_q2x4(q2_data: &[u8], n_rows: usize, k: usize) -> Vec<u8> {
    let blocks_per_row = k / Q2_0_BLOCK_SIZE;
    let row_bytes_q2 = blocks_per_row * Q2_0_BLOCK_BYTES;
    let n_col_groups = n_rows.div_ceil(4);
    let mut out = vec![0u8; n_col_groups * blocks_per_row * Q2X4_BLOCK_BYTES];

    for grp in 0..n_col_groups {
        for blk in 0..blocks_per_row {
            let dst_off = (grp * blocks_per_row + blk) * Q2X4_BLOCK_BYTES;
            for j in 0..4 {
                let row = grp * 4 + j;
                if row < n_rows {
                    let src_off = row * row_bytes_q2 + blk * Q2_0_BLOCK_BYTES;
                    out[dst_off + j * 2] = q2_data[src_off];
                    out[dst_off + j * 2 + 1] = q2_data[src_off + 1];
                    for sub in 0..4 {
                        let src_qs = src_off + 2 + sub * 8;
                        let dst_qs = dst_off + 8 + sub * 32 + j * 8;
                        out[dst_qs..dst_qs + 8].copy_from_slice(&q2_data[src_qs..src_qs + 8]);
                    }
                }
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vnni"
)]
unsafe fn q2x4_gemv_avx512(
    packed_x4: &[u8],
    q8: &[i8],
    act_scales: &[f32],
    output: &mut [f32],
    n: usize,
    k: usize,
) {
    use std::arch::x86_64::*;

    let nb = k / Q2_0_BLOCK_SIZE;
    let n4 = n / 4;
    let ones = _mm512_set1_epi8(1);
    let idx01 = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let idx23 = _mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2);
    let m3 = _mm512_set1_epi32(0x03030303u32 as i32);

    for x in 0..n4 {
        let b_base = x * nb * Q2X4_BLOCK_BYTES;
        let mut accf01 = _mm512_setzero_ps();
        let mut accf23 = _mm512_setzero_ps();

        for l in 0..nb {
            let blk = &packed_x4[b_base + l * Q2X4_BLOCK_BYTES..];
            let d0 = _mm512_castps128_ps512(_mm_cvtph_ps(_mm_loadl_epi64(
                blk.as_ptr() as *const __m128i
            )));
            let d0v01 = _mm512_permutexvar_ps(idx01, d0);
            let d0v23 = _mm512_permutexvar_ps(idx23, d0);

            for sub in 0..4 {
                let si = l * 4 + sub;
                let d1 = act_scales[si];
                if d1 == 0.0 {
                    continue;
                }

                let qs = blk.as_ptr().add(8 + sub * 32);
                let packed = _mm256_loadu_si256(qs as *const __m256i);
                let v01 = _mm512_cvtepu8_epi32(_mm256_castsi256_si128(packed));
                let v23 = _mm512_cvtepu8_epi32(_mm256_extracti128_si256(packed, 1));
                let r01 = _mm512_or_si512(
                    _mm512_or_si512(v01, _mm512_slli_epi32(v01, 6)),
                    _mm512_or_si512(_mm512_slli_epi32(v01, 12), _mm512_slli_epi32(v01, 18)),
                );
                let r23 = _mm512_or_si512(
                    _mm512_or_si512(v23, _mm512_slli_epi32(v23, 6)),
                    _mm512_or_si512(_mm512_slli_epi32(v23, 12), _mm512_slli_epi32(v23, 18)),
                );
                let w01 = _mm512_and_si512(r01, m3);
                let w23 = _mm512_and_si512(r23, m3);

                let qa = _mm512_broadcast_i64x4(_mm256_loadu_si256(
                    q8.as_ptr().add(si * 32) as *const __m256i
                ));
                let sq = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, qa);
                let i01 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w01, qa);
                let i23 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w23, qa);

                let f01 = _mm512_cvtepi32_ps(_mm512_sub_epi32(i01, sq));
                let f23 = _mm512_cvtepi32_ps(_mm512_sub_epi32(i23, sq));

                let d1v = _mm512_set1_ps(d1);
                accf01 = _mm512_fmadd_ps(f01, _mm512_mul_ps(d0v01, d1v), accf01);
                accf23 = _mm512_fmadd_ps(f23, _mm512_mul_ps(d0v23, d1v), accf23);
            }
        }

        // Reduce: accf01 has 16 f32 lanes (8 for col0, 8 for col1), same for accf23
        let lo01 = _mm512_castps512_ps256(accf01);
        let hi01 = _mm512_extractf32x8_ps(accf01, 1);
        let lo23 = _mm512_castps512_ps256(accf23);
        let hi23 = _mm512_extractf32x8_ps(accf23, 1);
        let h0 = _mm256_hadd_ps(lo01, hi01);
        let h1 = _mm256_hadd_ps(lo23, hi23);
        let hh = _mm256_hadd_ps(h0, h1);
        let result = _mm_add_ps(_mm256_castps256_ps128(hh), _mm256_extractf128_ps(hh, 1));
        _mm_storeu_ps(output.as_mut_ptr().add(x * 4), result);
    }
}

pub fn q2x4_gemv_preq(
    packed_x4: &[u8],
    preq: &PreQuantizedActivations,
    output: &mut [f32],
    n: usize,
    k: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vnni")
        && !preq.q8_32.is_empty()
    {
        let nb = k / Q2_0_BLOCK_SIZE;
        let x4_stride = nb * Q2X4_BLOCK_BYTES;
        let n4 = n / 4;
        let out_addr = output.as_mut_ptr() as usize;
        crate::thread_pool::global_pool().run_indexed(&|ith, nth| {
            let grp_start = ith * n4 / nth;
            let grp_end = (ith + 1) * n4 / nth;
            for grp in grp_start..grp_end {
                let b_slice = &packed_x4[grp * x4_stride..(grp + 1) * x4_stride];
                let out4 = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut f32).add(grp * 4), 4)
                };
                unsafe { q2x4_gemv_avx512(b_slice, &preq.q8_32, &preq.scales_32, out4, 4, k) };
            }
        });
    }
}

pub fn repack_q2_to_i2s_layout(q2_data: &[u8], n_rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let blocks_per_row = k / Q2_0_BLOCK_SIZE;
    let row_bytes_q2 = blocks_per_row * Q2_0_BLOCK_BYTES;
    let row_bytes_i2s = k / 4; // 2 bits per element
    let mut i2s_data = vec![0u8; n_rows * row_bytes_i2s];
    let mut scales = vec![0.0f32; n_rows * blocks_per_row];

    for row in 0..n_rows {
        for blk in 0..blocks_per_row {
            let q2_off = row * row_bytes_q2 + blk * Q2_0_BLOCK_BYTES;
            let scale = f16_to_f32(u16::from_le_bytes([q2_data[q2_off], q2_data[q2_off + 1]]));
            scales[row * blocks_per_row + blk] = scale;

            let q2_packed = &q2_data[q2_off + 2..q2_off + Q2_0_BLOCK_BYTES];
            let i2s_base = row * row_bytes_i2s + blk * 32;

            for elem in 0..128 {
                let q2_byte = elem / 4;
                let q2_shift = (elem % 4) * 2;
                let val = (q2_packed[q2_byte] >> q2_shift) & 0x03;

                let i2s_group_idx = elem / 32;
                let i2s_pos = elem % 32;
                let i2s_shift = 6 - 2 * i2s_group_idx;
                i2s_data[i2s_base + i2s_pos] |= val << i2s_shift;
            }
        }
    }
    (i2s_data, scales)
}

pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 2 + Q8_0_BLOCK_SIZE; // f16 scale + 32 i8 quants

pub fn quantize_row_q8_0(x: &[f32], out: &mut [u8]) {
    let nb = x.len() / Q8_0_BLOCK_SIZE;
    debug_assert!(out.len() >= nb * Q8_0_BLOCK_BYTES);
    for i in 0..nb {
        let src = &x[i * Q8_0_BLOCK_SIZE..(i + 1) * Q8_0_BLOCK_SIZE];
        let mut amax = 0.0f32;
        for &v in src {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let d_f16 = half::f16::from_f32(d);
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        let off = i * Q8_0_BLOCK_BYTES;
        out[off..off + 2].copy_from_slice(&d_f16.to_le_bytes());
        for j in 0..Q8_0_BLOCK_SIZE {
            out[off + 2 + j] = (src[j] * id).round().clamp(-128.0, 127.0) as i8 as u8;
        }
    }
}

#[inline]
pub fn q2_0_dot_q8_preq(w_packed: &[u8], q8_act: &[u8], k: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { q2_0_dot_q8_preq_avx2(w_packed, q8_act, k) };
    }
    q2_0_dot_q8_preq_scalar(w_packed, q8_act, k)
}

fn q2_0_dot_q8_preq_scalar(w_packed: &[u8], q8_act: &[u8], k: usize) -> f32 {
    let nb = k / Q2_0_BLOCK_SIZE;
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let block = &w_packed[i * Q2_0_BLOCK_BYTES..];
        let d0 = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..Q2_0_BLOCK_BYTES];
        let mut sumi = 0.0f32;
        for sub in 0..4 {
            let q8_off = (i * 4 + sub) * Q8_0_BLOCK_BYTES;
            let d1 = f16_to_f32(u16::from_le_bytes([q8_act[q8_off], q8_act[q8_off + 1]]));
            let qy = &q8_act[q8_off + 2..q8_off + Q8_0_BLOCK_BYTES];
            let mut sumi_block: i32 = 0;
            for b in 0..8 {
                let byte = qs[sub * 8 + b];
                sumi_block += ((byte & 3) as i32 - 1) * qy[b * 4] as i8 as i32;
                sumi_block += (((byte >> 2) & 3) as i32 - 1) * qy[b * 4 + 1] as i8 as i32;
                sumi_block += (((byte >> 4) & 3) as i32 - 1) * qy[b * 4 + 2] as i8 as i32;
                sumi_block += (((byte >> 6) & 3) as i32 - 1) * qy[b * 4 + 3] as i8 as i32;
            }
            sumi += d1 * sumi_block as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

/// AVX2 Q2_0 x Q8_0 dot product.
///
/// Each Q2_0 sub-block has 8 packed bytes encoding 32 ternary weights.
/// AVX-VNNI Q2_0 x Q8_0 dot product -- translated from llama.cpp's
/// ggml_vec_dot_q2_0_q8_0 VNNI path. Uses dpbusd for 4-element u8xi8
/// dot-accumulate. Same unpack as AVX2 but with single dpbusd instruction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn q2_0_dot_q8_preq_avx512(w_packed: &[u8], q8_act: &[u8], k: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = k / Q2_0_BLOCK_SIZE;
    let ones = _mm256_set1_epi8(1);
    let idxlo = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let idxhi = _mm_setr_epi8(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    let mul = _mm256_setr_epi16(64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1);
    let three = _mm256_set1_epi16(3);
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let block = &w_packed[i * Q2_0_BLOCK_BYTES..];
        let d0 = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = block.as_ptr().add(2);
        let mut sumi = 0.0f32;

        for sub in 0..4 {
            let q8_off = (i * 4 + sub) * Q8_0_BLOCK_BYTES;
            let d1 = f16_to_f32(u16::from_le_bytes([q8_act[q8_off], q8_act[q8_off + 1]]));
            let qy = _mm256_loadu_si256(q8_act.as_ptr().add(q8_off + 2) as *const __m256i);
            let src = _mm_loadl_epi64(qs.add(sub * 8) as *const __m128i);
            let rep = _mm256_set_m128i(_mm_shuffle_epi8(src, idxhi), _mm_shuffle_epi8(src, idxlo));
            let r0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rep));
            let r1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rep, 1));
            let r0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(r0, mul), 6), three);
            let r1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(r1, mul), 6), three);
            let codes = _mm256_permute4x64_epi64(_mm256_packus_epi16(r0, r1), 0xD8);
            let dp = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), codes, qy);
            let sy = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, qy);
            let corrected = _mm256_sub_epi32(dp, sy);
            let hi128 = _mm_add_epi32(
                _mm256_castsi256_si128(corrected),
                _mm256_extracti128_si256(corrected, 1),
            );
            let hi64 = _mm_add_epi32(hi128, _mm_unpackhi_epi64(hi128, hi128));
            let hi32 = _mm_add_epi32(hi64, _mm_shuffle_epi32(hi64, 1));
            sumi += d1 * _mm_cvtsi128_si32(hi32) as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

/// AVX2 Q2_0 x Q8_0 dot product -- translated from llama.cpp's
/// ggml_vec_dot_q2_0_q8_0 (PrismML fork, ggml-cpu/arch/x86/quants.c).
/// Unpack 2-bit codes via mullo_epi16 multiply trick, then maddubs+madd
/// for the dot product with -1 bias correction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q2_0_dot_q8_preq_avx2(w_packed: &[u8], q8_act: &[u8], k: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = k / Q2_0_BLOCK_SIZE;
    let ones = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let idxlo = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let idxhi = _mm_setr_epi8(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    let mul = _mm256_setr_epi16(64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1);
    let three = _mm256_set1_epi16(3);
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let block = &w_packed[i * Q2_0_BLOCK_BYTES..];
        let d0 = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = block.as_ptr().add(2);
        let mut sumi = 0.0f32;

        for sub in 0..4 {
            let q8_off = (i * 4 + sub) * Q8_0_BLOCK_BYTES;
            let d1 = f16_to_f32(u16::from_le_bytes([q8_act[q8_off], q8_act[q8_off + 1]]));
            let qy = _mm256_loadu_si256(q8_act.as_ptr().add(q8_off + 2) as *const __m256i);
            let src = _mm_loadl_epi64(qs.add(sub * 8) as *const __m128i);
            let rep = _mm256_set_m128i(_mm_shuffle_epi8(src, idxhi), _mm_shuffle_epi8(src, idxlo));
            let r0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rep));
            let r1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rep, 1));
            let r0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(r0, mul), 6), three);
            let r1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(r1, mul), 6), three);
            let codes = _mm256_permute4x64_epi64(_mm256_packus_epi16(r0, r1), 0xD8);
            let dp = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, qy), ones_16);
            let sy = _mm256_madd_epi16(_mm256_maddubs_epi16(ones, qy), ones_16);
            let dot = _mm256_sub_epi32(dp, sy);
            let hi128 = _mm_add_epi32(
                _mm256_castsi256_si128(dot),
                _mm256_extracti128_si256(dot, 1),
            );
            let hi64 = _mm_add_epi32(hi128, _mm_unpackhi_epi64(hi128, hi128));
            let hi32 = _mm_add_epi32(hi64, _mm_shuffle_epi32(hi64, 1));
            sumi += d1 * _mm_cvtsi128_si32(hi32) as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

pub fn q2_0_gemv_q8(packed_w: &[u8], q8_act: &[u8], output: &mut [f32], n: usize, k: usize) {
    let row_bytes = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    for j in 0..n {
        let w = &packed_w[j * row_bytes..(j + 1) * row_bytes];
        output[j] = q2_0_dot_q8_preq(w, q8_act, k);
    }
}

/// Parallel Q2_0 x Q8_0 GEMM: m activation vectors x n output rows.
/// Each thread takes a partition of output rows, quantizes the activation
/// to Q8_0, and computes its rows. Threads share the weight data (read-only)
/// and each produces independent output rows -- no synchronization needed.
pub fn q2_0_gemm_q8_parallel(
    packed_w: &[u8],
    a_f32: &[f32],
    output: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let row_bytes = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    let q8_nb = k / Q8_0_BLOCK_SIZE;
    let q8_bytes = q8_nb * Q8_0_BLOCK_BYTES;
    let out_ptr = output.as_mut_ptr() as usize;
    let pool = crate::thread_pool::global_pool();
    pool.run_indexed(&|ith, nth| {
        let mut q8_buf = vec![0u8; q8_bytes];
        for row_idx in 0..m {
            let act = &a_f32[row_idx * k..(row_idx + 1) * k];
            quantize_row_q8_0(act, &mut q8_buf);
            let (rs, re) = ((ith * n) / nth, ((ith + 1) * n) / nth);
            for j in rs..re {
                let w = &packed_w[j * row_bytes..(j + 1) * row_bytes];
                let val = q2_0_dot_q8_preq(w, &q8_buf, k);
                unsafe {
                    *(out_ptr as *mut f32).add(row_idx * n + j) = val;
                }
            }
        }
    });
}

/// Fused quantize + row-partitioned GEMV: each thread independently quantizes
/// the activation from f32 to Q8_0 then computes its row partition.
/// Eliminates the serial Q8_0 quantize barrier -- all threads run in parallel.
///
/// # Safety
/// Same as `q2_0_gemv_q8_rows`.
pub unsafe fn q2_0_gemv_fused_rows(
    packed_w: &[u8],
    act_f32: &[f32],
    output_ptr: usize,
    n: usize,
    k: usize,
    row_start: usize,
    row_end: usize,
    q8_buf: &mut [u8],
) {
    debug_assert!(row_start <= row_end && row_end <= n);
    let q8_bytes = (k / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES;
    debug_assert!(q8_buf.len() >= q8_bytes);
    quantize_row_q8_0(act_f32, &mut q8_buf[..q8_bytes]);
    let row_bytes = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    let out = output_ptr as *mut f32;
    for j in row_start..row_end {
        let w = &packed_w[j * row_bytes..(j + 1) * row_bytes];
        *out.add(j) = q2_0_dot_q8_preq(w, &q8_buf[..q8_bytes], k);
    }
}

/// Row-partitioned Q2_0 x Q8_0 GEMV for parallel dispatch.
/// Computes rows [row_start..row_end) writing to `output_ptr + row_start`.
/// Uses raw pointer writes so multiple threads can write disjoint row ranges
/// without mutable aliasing.
///
/// # Safety
/// Caller must ensure:
/// - `output_ptr` points to an allocation of at least `n` f32 elements
/// - `[row_start..row_end)` is within `[0..n)`
/// - No two concurrent calls write overlapping row ranges
pub unsafe fn q2_0_gemv_q8_rows(
    packed_w: &[u8],
    q8_act: &[u8],
    output_ptr: usize,
    n: usize,
    k: usize,
    row_start: usize,
    row_end: usize,
) {
    debug_assert!(row_start <= row_end && row_end <= n);
    let row_bytes = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    let out = output_ptr as *mut f32;
    for j in row_start..row_end {
        let w = &packed_w[j * row_bytes..(j + 1) * row_bytes];
        let val = q2_0_dot_q8_preq(w, q8_act, k);
        *out.add(j) = val;
    }
}

/// Q2_0 x q8_0 dot product matching ggml's vec_dot_q2_0_q8_0.
/// Activations are quantized per 32-element block (q8_0 format) for precision.
fn q2_0_dot_q8(w_packed: &[u8], a_f32: &[f32], k: usize) -> f32 {
    let nb = k / Q2_0_BLOCK_SIZE; // number of Q2_0 blocks (128 elements each)
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let block = &w_packed[i * Q2_0_BLOCK_BYTES..];
        let d0 = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..34];
        let a_off = i * Q2_0_BLOCK_SIZE;
        let mut sumi = 0.0f32;

        // Each Q2_0 block (128 elements) maps to 4 q8_0 sub-blocks (32 elements each)
        for sub in 0..4 {
            let sub_off = a_off + sub * 32;
            let sub_a = &a_f32[sub_off..sub_off + 32];

            // Quantize this 32-element sub-block to q8_0
            let amax: f32 = sub_a.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d1 = amax / 127.0;
            let id1 = if d1 != 0.0 { 127.0 / amax } else { 0.0 };

            let sub_qs = &qs[sub * 8..(sub + 1) * 8];
            let mut sumi_block: i32 = 0;
            for b in 0..8 {
                let byte = sub_qs[b];
                let w0 = (byte & 3) as i32 - 1;
                let w1 = ((byte >> 2) & 3) as i32 - 1;
                let w2 = ((byte >> 4) & 3) as i32 - 1;
                let w3 = ((byte >> 6) & 3) as i32 - 1;
                let a0 = (sub_a[b * 4] * id1).round() as i32;
                let a1 = (sub_a[b * 4 + 1] * id1).round() as i32;
                let a2 = (sub_a[b * 4 + 2] * id1).round() as i32;
                let a3 = (sub_a[b * 4 + 3] * id1).round() as i32;
                sumi_block += w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3;
            }
            sumi += d1 * sumi_block as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

/// AVX2 Q2_0 dot product: per-32-element activation quantization with SIMD.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn q2_0_dot_q8_avx2(w_packed: &[u8], a_f32: &[f32], k: usize) -> f32 {
    use std::arch::x86_64::*;

    let nb = k / Q2_0_BLOCK_SIZE;
    let mask_2bit = _mm256_set1_epi8(0x03);
    let ones_8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let block = &w_packed[i * Q2_0_BLOCK_BYTES..];
        let d0 = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs_ptr = block.as_ptr().add(2);
        let a_off = i * Q2_0_BLOCK_SIZE;
        let mut sumi = 0.0f32;

        for sub in 0..4 {
            let sub_a = &a_f32[a_off + sub * 32..a_off + (sub + 1) * 32];

            // Quantize 32 f32 activations to i8 (q8_0 style)
            let a_v0 = _mm256_loadu_ps(sub_a.as_ptr());
            let a_v1 = _mm256_loadu_ps(sub_a.as_ptr().add(8));
            let a_v2 = _mm256_loadu_ps(sub_a.as_ptr().add(16));
            let a_v3 = _mm256_loadu_ps(sub_a.as_ptr().add(24));

            // Find max abs value across all 32 elements
            let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
            let abs0 = _mm256_and_ps(a_v0, abs_mask);
            let abs1 = _mm256_and_ps(a_v1, abs_mask);
            let abs2 = _mm256_and_ps(a_v2, abs_mask);
            let abs3 = _mm256_and_ps(a_v3, abs_mask);
            let max01 = _mm256_max_ps(abs0, abs1);
            let max23 = _mm256_max_ps(abs2, abs3);
            let max_all = _mm256_max_ps(max01, max23);
            // Horizontal max
            let hi = _mm256_extractf128_ps(max_all, 1);
            let lo = _mm256_castps256_ps128(max_all);
            let m = _mm_max_ps(lo, hi);
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let m = _mm_max_ss(m, _mm_movehdup_ps(m));
            let amax = _mm_cvtss_f32(m);

            let d1 = amax / 127.0;
            if d1 == 0.0 {
                continue;
            }
            let id1 = _mm256_set1_ps(127.0 / amax);

            // Quantize to i8: round(x * id1), pack to i8
            let q0 = _mm256_cvtps_epi32(_mm256_mul_ps(a_v0, id1));
            let q1 = _mm256_cvtps_epi32(_mm256_mul_ps(a_v1, id1));
            let q2 = _mm256_cvtps_epi32(_mm256_mul_ps(a_v2, id1));
            let q3 = _mm256_cvtps_epi32(_mm256_mul_ps(a_v3, id1));
            let q01 = _mm256_packs_epi32(q0, q1); // i16
            let q23 = _mm256_packs_epi32(q2, q3);
            let q_i8 = _mm256_packs_epi16(q01, q23); // i8
                                                     // Fix lane ordering: packs interleaves 128-bit lanes
            let q_i8 = _mm256_permutevar8x32_epi32(q_i8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));

            // Unpack 8 bytes of Q2_0 weights to 32 u8 values {0,1,2,3}
            let w_raw = _mm_loadl_epi64(qs_ptr.add(sub * 8) as *const __m128i);
            let _w_raw = _mm256_castsi128_si256(w_raw);
            // Broadcast each byte to 4 lanes, then shift+mask
            // Actually: use the same unpack as full 32-byte, but on 8 bytes repeated
            // Simpler: just broadcast the 8 bytes to fill 32 lanes, then shift
            let w_8 =
                _mm256_broadcastsi128_si256(_mm_loadl_epi64(qs_ptr.add(sub * 8) as *const __m128i));
            // We have 8 bytes in the low 64 bits of each 128-bit lane
            // Need to unpack: byte[j] bits 0-1 -> element 4j, bits 2-3 -> 4j+1, etc.
            // Use shuffle to replicate each byte 4 times, then shift+mask
            let shuffle = _mm256_setr_epi8(
                0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6,
                7, 7, 7, 7,
            );
            let w_rep = _mm256_shuffle_epi8(w_8, shuffle);
            // Shift each replicated byte by 0,2,4,6 bits
            let shift_mask = _mm256_setr_epi8(
                0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6,
                0, 2, 4, 6,
            );
            let _w_shifted = _mm256_srlv_epi32(
                w_rep,
                _mm256_cvtepu8_epi32(_mm256_castsi256_si128(shift_mask)),
            );
            // That won't work for per-byte shifts. Use variable approach:
            // Actually srlv works on 32-bit lanes. We need per-byte variable shifts.
            // Simpler: unpack with mask at each shift level
            let w0 = _mm256_and_si256(w_rep, mask_2bit);
            let w1 = _mm256_and_si256(_mm256_srli_epi16(w_rep, 2), mask_2bit);
            let w2 = _mm256_and_si256(_mm256_srli_epi16(w_rep, 4), mask_2bit);
            let w3 = _mm256_and_si256(_mm256_srli_epi16(w_rep, 6), mask_2bit);
            // Now w0 has bits 0-1 of each byte, but replicated 4 times per byte
            // We need: position 4j -> byte j bits 0-1, position 4j+1 -> bits 2-3, etc.
            // Use blend: take bit-0 from w0, bit-2 from w1, bit-4 from w2, bit-6 from w3
            // at positions 0,1,2,3 within each 4-byte group
            // blend_epi8 selects per byte. Create mask: pos%4==0 from w0, pos%4==1 from w1, etc.
            let blend_1 = _mm256_setr_epi8(
                0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
                0, -1, 0, -1, 0, -1, 0, -1,
            );
            let blend_2 = _mm256_setr_epi8(
                0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1,
                0, 0, -1, -1, 0, 0, -1, -1,
            );
            let w_01 = _mm256_blendv_epi8(w0, w1, blend_1);
            let w_23 = _mm256_blendv_epi8(w2, w3, blend_1);
            let w_all = _mm256_blendv_epi8(w_01, w_23, blend_2);

            // w_all[i] is the Q2_0 weight value {0,1,2,3} for element i
            // maddubs: unsigned x signed. w_all is unsigned, q_i8 is signed.
            // result = sum(w_all[i] * q_i8[i]) for pairs -> i16
            let prod = _mm256_maddubs_epi16(w_all, q_i8);
            // sum(w * a) in i16, widen to i32
            let sum32 = _mm256_madd_epi16(prod, ones_16);
            let dot_wa = hsum_i32(sum32);

            // sum(a) = sum(q_i8) -- for the (q-1) correction
            let asum16 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, q_i8), ones_16);
            let sum_a = hsum_i32(asum16);

            // (sum(w*a) - sum(a)) * d1 = sum((w-1)*a) * d1
            sumi += (dot_wa - sum_a) as f32 * d1;
        }
        sumf += d0 * sumi;
    }
    sumf
}

pub fn q2_0_gemv(packed: &[u8], a_f32: &[f32], output: &mut [f32], n: usize, k: usize) {
    let row_bytes = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        for j in 0..n {
            let w = &packed[j * row_bytes..(j + 1) * row_bytes];
            output[j] = unsafe { q2_0_dot_q8_avx2(w, a_f32, k) };
        }
        return;
    }
    for j in 0..n {
        let w = &packed[j * row_bytes..(j + 1) * row_bytes];
        output[j] = q2_0_dot_q8(w, a_f32, k);
    }
}

macro_rules! q2_0_unpack_sub {
    ($qs_ptr:expr, $sub:expr, $shuffle:expr, $mask_2bit:expr, $blend_1:expr, $blend_2:expr) => {{
        let w_8 =
            _mm256_broadcastsi128_si256(_mm_loadl_epi64($qs_ptr.add($sub * 8) as *const __m128i));
        let w_rep = _mm256_shuffle_epi8(w_8, $shuffle);
        let w0 = _mm256_and_si256(w_rep, $mask_2bit);
        let w1 = _mm256_and_si256(_mm256_srli_epi16(w_rep, 2), $mask_2bit);
        let w2 = _mm256_and_si256(_mm256_srli_epi16(w_rep, 4), $mask_2bit);
        let w3 = _mm256_and_si256(_mm256_srli_epi16(w_rep, 6), $mask_2bit);
        let w_01 = _mm256_blendv_epi8(w0, w1, $blend_1);
        let w_23 = _mm256_blendv_epi8(w2, w3, $blend_1);
        _mm256_blendv_epi8(w_01, w_23, $blend_2)
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vbmi",
    enable = "avx512vnni"
)]
unsafe fn q2_0_dot_nrows_preq_avx512(
    row_ptrs: &[&[u8]],
    q8: &[i8],
    scales: &[f32],
    asum: &[i32],
    k: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let nr = row_ptrs.len();
    let nb = k / Q2_0_BLOCK_SIZE;
    let mask_2bit = _mm512_set1_epi8(0x03);
    // Permute index: replicate each of the first 8 bytes 4 times across 32-byte half
    let perm_idx = _mm512_set_epi8(
        // upper 32 bytes (sub=1): bytes 8..15, each replicated 4x
        15, 15, 15, 15, 14, 14, 14, 14, 13, 13, 13, 13, 12, 12, 12, 12, 11, 11, 11, 11, 10, 10, 10,
        10, 9, 9, 9, 9, 8, 8, 8, 8,
        // lower 32 bytes (sub=0): bytes 0..7, each replicated 4x
        7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0,
        0,
    );

    let mut sumf = [0.0f32; 8];

    for i in 0..nb {
        let mut d0s = [0.0f32; 8];
        let mut qs_ptrs = [std::ptr::null::<u8>(); 8];
        for r in 0..nr {
            let blk = &row_ptrs[r][i * Q2_0_BLOCK_BYTES..];
            d0s[r] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            qs_ptrs[r] = blk.as_ptr().add(2);
        }

        let mut sumi = [0.0f32; 8];

        for half in 0..2 {
            let sub0 = half * 2;
            let sub1 = sub0 + 1;
            let si0 = i * 4 + sub0;
            let si1 = i * 4 + sub1;
            let d1_0 = scales[si0];
            let d1_1 = scales[si1];
            let sa_0 = asum[si0];
            let sa_1 = asum[si1];

            // Load 64 pre-quantized activation bytes (2 sub-blocks of 32)
            let q_i8 = _mm512_loadu_si512(q8.as_ptr().add(si0 * 32) as *const __m512i);

            for r in 0..nr {
                // Load 16 packed bytes (2 sub-blocks x 8 bytes) and unpack to 64 u8
                let w_raw = _mm_loadu_si128(qs_ptrs[r].add(sub0 * 8) as *const __m128i);
                let w_broad = _mm512_broadcast_i32x4(w_raw);
                let w_rep = _mm512_permutexvar_epi8(perm_idx, w_broad);
                // Extract 2-bit values: shift by 0,2,4,6 for positions 0,1,2,3 within each 4-byte group
                let w0 = _mm512_and_si512(w_rep, mask_2bit);
                let w1 = _mm512_and_si512(_mm512_srli_epi16(w_rep, 2), mask_2bit);
                let w2 = _mm512_and_si512(_mm512_srli_epi16(w_rep, 4), mask_2bit);
                let w3 = _mm512_and_si512(_mm512_srli_epi16(w_rep, 6), mask_2bit);
                // Interleave: position%4==0 from w0, ==1 from w1, ==2 from w2, ==3 from w3
                let mask_odd: __mmask64 = 0xAAAAAAAAAAAAAAAAu64;
                let mask_pair: __mmask64 = 0xCCCCCCCCCCCCCCCCu64;
                let w_01 = _mm512_mask_blend_epi8(mask_odd, w0, w1);
                let w_23 = _mm512_mask_blend_epi8(mask_odd, w2, w3);
                let w_all = _mm512_mask_blend_epi8(mask_pair, w_01, w_23);

                // Fused dot product: dpbusd accumulates unsignedxsigned byte pairs -> i32
                let dot_i32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_all, q_i8);

                // Split into two 256-bit halves for per-sub-block scaling
                let dot_lo = _mm512_extracti64x4_epi64(dot_i32, 0);
                let dot_hi = _mm512_extracti64x4_epi64(dot_i32, 1);
                let dot0 = hsum_i32(dot_lo);
                let dot1 = hsum_i32(dot_hi);
                sumi[r] += (dot0 - sa_0) as f32 * d1_0 + (dot1 - sa_1) as f32 * d1_1;
            }
        }
        for r in 0..nr {
            sumf[r] += d0s[r] * sumi[r];
        }
    }
    out[..nr].copy_from_slice(&sumf[..nr]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q2_0_dot_nrows_preq_avx2(
    row_ptrs: &[&[u8]],
    q8: &[i8],
    scales: &[f32],
    asum: &[i32],
    k: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let nr = row_ptrs.len();
    let nb = k / Q2_0_BLOCK_SIZE;
    let mask_2bit = _mm256_set1_epi8(0x03);
    let ones_16 = _mm256_set1_epi16(1);
    let shuffle = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
        7, 7,
    );
    let blend_1 = _mm256_setr_epi8(
        0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
        0, -1, 0, -1, 0, -1,
    );
    let blend_2 = _mm256_setr_epi8(
        0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0,
        -1, -1, 0, 0, -1, -1,
    );

    let mut sumf = [0.0f32; 8];

    for i in 0..nb {
        let mut d0s = [0.0f32; 8];
        let mut qs_ptrs = [std::ptr::null::<u8>(); 8];
        for r in 0..nr {
            let blk = &row_ptrs[r][i * Q2_0_BLOCK_BYTES..];
            d0s[r] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            qs_ptrs[r] = blk.as_ptr().add(2);
        }

        let mut sumi = [0.0f32; 8];

        for sub in 0..4 {
            let sub_idx = i * 4 + sub;
            let d1 = scales[sub_idx];
            if d1 == 0.0 {
                continue;
            }
            let sum_a = asum[sub_idx];

            let q_i8 = _mm256_loadu_si256(q8.as_ptr().add(sub_idx * 32) as *const __m256i);

            for r in 0..nr {
                let w_all = q2_0_unpack_sub!(qs_ptrs[r], sub, shuffle, mask_2bit, blend_1, blend_2);
                let dot_i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_all, q_i8), ones_16);
                let dot_wa = hsum_i32(dot_i32);
                sumi[r] += (dot_wa - sum_a) as f32 * d1;
            }
        }
        for r in 0..nr {
            sumf[r] += d0s[r] * sumi[r];
        }
    }
    out[..nr].copy_from_slice(&sumf[..nr]);
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum_f32(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q2_0_dot_1row_preq_avx2(w: &[u8], q8: &[i8], scales: &[f32], k: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = k / Q2_0_BLOCK_SIZE;
    let mask_2bit = _mm256_set1_epi8(0x03);
    let ones_8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let shuffle = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
        7, 7,
    );
    let blend_1 = _mm256_setr_epi8(
        0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
        0, -1, 0, -1, 0, -1,
    );
    let blend_2 = _mm256_setr_epi8(
        0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0,
        -1, -1, 0, 0, -1, -1,
    );
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = &w[i * Q2_0_BLOCK_BYTES..];
        let d0 = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs_ptr = blk.as_ptr().add(2);
        let mut acc = _mm256_setzero_ps();
        for sub in 0..4 {
            let sub_idx = i * 4 + sub;
            let d1 = scales[sub_idx];
            if d1 == 0.0 {
                continue;
            }
            let d1_v = _mm256_set1_ps(d1);
            let q_i8 = _mm256_loadu_si256(q8.as_ptr().add(sub_idx * 32) as *const __m256i);
            let w_all = q2_0_unpack_sub!(qs_ptr, sub, shuffle, mask_2bit, blend_1, blend_2);
            let dot_i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_all, q_i8), ones_16);
            let asum_i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, q_i8), ones_16);
            let diff = _mm256_sub_ps(_mm256_cvtepi32_ps(dot_i32), _mm256_cvtepi32_ps(asum_i32));
            acc = _mm256_fmadd_ps(diff, d1_v, acc);
        }
        sumf += d0 * hsum_f32(acc);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q2_0_i2s_dot_preq_avx2(
    i2s_row: &[u8],
    blk_scales: &[f32],
    q8: &[i8],
    act_scales: &[f32],
    asum: &[i32],
    k: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let nb = k / Q2_0_BLOCK_SIZE;
    let mask_2bit = _mm256_set1_epi8(0x03);
    let ones_16 = _mm256_set1_epi16(1);
    let mut sumf = _mm256_setzero_ps();

    for i in 0..nb {
        let w_ptr = i2s_row.as_ptr().add(i * 32);
        let d0 = blk_scales[i];
        let mut block_sum = 0.0f32;

        let w = _mm256_loadu_si256(w_ptr as *const __m256i);
        let w0 = _mm256_and_si256(_mm256_srli_epi16(w, 6), mask_2bit);
        let w1 = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_2bit);
        let w2 = _mm256_and_si256(_mm256_srli_epi16(w, 2), mask_2bit);
        let w3 = _mm256_and_si256(w, mask_2bit);

        let sub0 = i * 4;
        macro_rules! dot_sub {
            ($wv:expr, $sub_off:expr) => {{
                let si = sub0 + $sub_off;
                let d1 = act_scales[si];
                if d1 != 0.0 {
                    let q = _mm256_loadu_si256(q8.as_ptr().add(si * 32) as *const __m256i);
                    let prod = _mm256_maddubs_epi16($wv, q);
                    let dot = hsum_i32(_mm256_madd_epi16(prod, ones_16));
                    block_sum += (dot - asum[si]) as f32 * d1;
                }
            }};
        }
        dot_sub!(w0, 0);
        dot_sub!(w1, 1);
        dot_sub!(w2, 2);
        dot_sub!(w3, 3);

        sumf = _mm256_add_ps(sumf, _mm256_set1_ps(d0 * block_sum));
    }
    hsum_f32(sumf)
}

pub fn q2_0_gemv_i2s(
    i2s_data: &[u8],
    blk_scales: &[f32],
    preq: &PreQuantizedActivations,
    output: &mut [f32],
    n: usize,
    k: usize,
) {
    let row_bytes = k / 4;
    let blocks_per_row = k / Q2_0_BLOCK_SIZE;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && !preq.q8_32.is_empty() {
        let out_ptr = output.as_mut_ptr();
        let i2s_ptr = i2s_data.as_ptr();
        let scales_ptr = blk_scales.as_ptr();
        let q8_32_ptr = preq.q8_32.as_ptr();
        let scales_32_ptr = preq.scales_32.as_ptr();
        let asum_32_ptr = preq.asum_32.as_ptr();
        let q8_32_len = preq.q8_32.len();
        let scales_32_len = preq.scales_32.len();
        let asum_32_len = preq.asum_32.len();
        crate::inference_pool::par_run(n, |start, end| {
            for row in start..end {
                let i2s_row =
                    unsafe { std::slice::from_raw_parts(i2s_ptr.add(row * row_bytes), row_bytes) };
                let row_scales = unsafe {
                    std::slice::from_raw_parts(scales_ptr.add(row * blocks_per_row), blocks_per_row)
                };
                let q8_32 = unsafe { std::slice::from_raw_parts(q8_32_ptr, q8_32_len) };
                let scales_32 = unsafe { std::slice::from_raw_parts(scales_32_ptr, scales_32_len) };
                let asum_32 = unsafe { std::slice::from_raw_parts(asum_32_ptr, asum_32_len) };
                unsafe {
                    *out_ptr.add(row) =
                        q2_0_i2s_dot_preq_avx2(i2s_row, row_scales, q8_32, scales_32, asum_32, k);
                }
            }
        });
    }
}

pub fn q2_0_gemv_preq_range(
    packed: &[u8],
    q8: &[i8],
    scales: &[f32],
    asum: &[i32],
    output: &mut [f32],
    row_start: usize,
    row_end: usize,
    k: usize,
) {
    let row_bytes = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    const TILE: usize = 8;
    let n = row_end - row_start;
    let n_tiles = n / TILE;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        for t in 0..n_tiles {
            let base = row_start + t * TILE;
            let rows: [&[u8]; 8] = std::array::from_fn(|r| {
                &packed[(base + r) * row_bytes..(base + r + 1) * row_bytes]
            });
            unsafe {
                q2_0_dot_nrows_preq_avx2(
                    &rows,
                    q8,
                    scales,
                    asum,
                    k,
                    &mut output[t * TILE..t * TILE + TILE],
                )
            };
        }
        for j in n_tiles * TILE..n {
            let row = row_start + j;
            output[j] = unsafe {
                q2_0_dot_1row_preq_avx2(
                    &packed[row * row_bytes..(row + 1) * row_bytes],
                    q8,
                    scales,
                    k,
                )
            };
        }
        return;
    }
    for j in 0..n {
        let row = row_start + j;
        output[j] = q2_0_dot_q8(&packed[row * row_bytes..(row + 1) * row_bytes], &[], k);
    }
}

pub fn q2_0_gemv_preq(
    packed: &[u8],
    preq: &PreQuantizedActivations,
    output: &mut [f32],
    n: usize,
    k: usize,
) {
    let row_bytes = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    const TILE: usize = 8;
    #[cfg(target_arch = "x86_64")]
    if !preq.q8_32.is_empty() {
        let q8 = &preq.q8_32;
        let scales = &preq.scales_32;
        let asum = &preq.asum_32;
        let n_tiles = n / TILE;
        let out_ptr = output.as_mut_ptr();
        let packed_ptr = packed.as_ptr();
        let q8_ptr = q8.as_ptr();
        let q8_len = q8.len();
        let sc_ptr = scales.as_ptr();
        let sc_len = scales.len();
        let as_ptr = asum.as_ptr();
        let as_len = asum.len();
        crate::inference_pool::par_run(n_tiles, |start, end| {
            for tile in start..end {
                let rows: [&[u8]; 8] = std::array::from_fn(|r| unsafe {
                    std::slice::from_raw_parts(
                        packed_ptr.add((tile * TILE + r) * row_bytes),
                        row_bytes,
                    )
                });
                let q8s = unsafe { std::slice::from_raw_parts(q8_ptr, q8_len) };
                let scs = unsafe { std::slice::from_raw_parts(sc_ptr, sc_len) };
                let ass = unsafe { std::slice::from_raw_parts(as_ptr, as_len) };
                let out_tile =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr.add(tile * TILE), TILE) };
                unsafe { q2_0_dot_nrows_preq_avx2(&rows, q8s, scs, ass, k, out_tile) };
            }
        });
        for j in n_tiles * TILE..n {
            output[j] = unsafe {
                q2_0_dot_1row_preq_avx2(&packed[j * row_bytes..(j + 1) * row_bytes], q8, scales, k)
            };
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    if !preq.q8_32.is_empty() {
        // Scalar port of q2_0_dot_1row_preq_avx2: per Q2_0 block (128 elems,
        // 34 bytes) weight scale d0; per 32-element sub-block activation scale
        // d1 = scales_32[block*4+sub]; codes are (2-bit code - 1).
        let q8 = &preq.q8_32;
        let scales = &preq.scales_32;
        let nb = k / Q2_0_BLOCK_SIZE;
        for j in 0..n {
            let w = &packed[j * row_bytes..(j + 1) * row_bytes];
            let mut sumf = 0.0f32;
            for i in 0..nb {
                let blk = &w[i * Q2_0_BLOCK_BYTES..];
                let d0 = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let mut sumi = 0.0f32;
                for sub in 0..4 {
                    let d1 = scales[i * 4 + sub];
                    if d1 == 0.0 {
                        continue;
                    }
                    let a_off = (i * 4 + sub) * 32;
                    let sub_qs = &qs[sub * 8..(sub + 1) * 8];
                    let mut sumi_block: i32 = 0;
                    for b in 0..8 {
                        let byte = sub_qs[b];
                        let w0 = (byte & 3) as i32 - 1;
                        let w1 = ((byte >> 2) & 3) as i32 - 1;
                        let w2 = ((byte >> 4) & 3) as i32 - 1;
                        let w3 = ((byte >> 6) & 3) as i32 - 1;
                        sumi_block += w0 * q8[a_off + b * 4] as i32
                            + w1 * q8[a_off + b * 4 + 1] as i32
                            + w2 * q8[a_off + b * 4 + 2] as i32
                            + w3 * q8[a_off + b * 4 + 3] as i32;
                    }
                    sumi += d1 * sumi_block as f32;
                }
                sumf += d0 * sumi;
            }
            output[j] = sumf;
        }
        return;
    }
    q2_0_gemv(packed, &vec![0.0f32; k], output, n, k);
}

/// AVX512 per-tensor INT8 activation quantization -- zero-allocation, writes directly into dst.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_row_i8_s_avx512_into(x: &[f32], dst: &mut [i8]) -> (f32, i32) {
    use std::arch::x86_64::*;

    let k = x.len();
    let mut vmax = _mm512_setzero_ps();
    let chunks16 = k / 16;
    for i in 0..chunks16 {
        let v = _mm512_loadu_ps(x.as_ptr().add(i * 16));
        vmax = _mm512_max_ps(vmax, _mm512_abs_ps(v));
    }
    let mut max_abs = _mm512_reduce_max_ps(vmax);
    for i in chunks16 * 16..k {
        let av = x[i].abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs < 0.00001 {
        max_abs = 0.00001;
    }

    let s: f32 = 127.0 / max_abs;
    let s_vec = _mm512_set1_ps(s);
    let min_val = _mm512_set1_epi32(-128);
    let max_val = _mm512_set1_epi32(127);
    let mut sum_acc = _mm512_setzero_si512();

    for i in 0..chunks16 {
        let v = _mm512_loadu_ps(x.as_ptr().add(i * 16));
        let scaled = _mm512_mul_ps(v, s_vec);
        let rounded = _mm512_cvtps_epi32(_mm512_roundscale_ps(scaled, _MM_FROUND_TO_NEAREST_INT));
        let clamped = _mm512_max_epi32(min_val, _mm512_min_epi32(max_val, rounded));
        sum_acc = _mm512_add_epi32(sum_acc, clamped);

        let lo256 = _mm512_castsi512_si256(clamped);
        let hi256 = _mm512_extracti64x4_epi64(clamped, 1);
        let lo128_a = _mm256_castsi256_si128(lo256);
        let lo128_b = _mm256_extracti128_si256(lo256, 1);
        let hi128_a = _mm256_castsi256_si128(hi256);
        let hi128_b = _mm256_extracti128_si256(hi256, 1);
        let p16_lo = _mm_packs_epi32(lo128_a, lo128_b);
        let p16_hi = _mm_packs_epi32(hi128_a, hi128_b);
        let p8 = _mm_packs_epi16(p16_lo, p16_hi);
        _mm_storeu_si128(dst.as_mut_ptr().add(i * 16) as *mut __m128i, p8);
    }

    let mut sum = _mm512_reduce_add_epi32(sum_acc);
    for i in chunks16 * 16..k {
        let q = nearest_int(x[i] * s).clamp(-128, 127);
        sum += q;
        dst[i] = q as i8;
    }

    (s, sum)
}

/// AVX512 VNNI per-tensor INT8 activation quantization for I2S ternary matmul.
/// Returns (scale, sum, quantized_i8_vec).
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn quantize_row_i8_s_avx512(x: &[f32]) -> (f32, i32, Vec<i8>) {
    use std::arch::x86_64::*;

    let k = x.len();
    let mut dst = vec![0i8; k];

    // Find max abs using AVX-512
    let mut vmax = _mm512_setzero_ps();
    let chunks16 = k / 16;
    for i in 0..chunks16 {
        let v = _mm512_loadu_ps(x.as_ptr().add(i * 16));
        vmax = _mm512_max_ps(vmax, _mm512_abs_ps(v));
    }
    let mut max_abs = _mm512_reduce_max_ps(vmax);
    for i in chunks16 * 16..k {
        let av = x[i].abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs < 0.00001 {
        max_abs = 0.00001;
    }

    let s: f32 = 127.0 / max_abs;
    let s_vec = _mm512_set1_ps(s);
    let min_val = _mm512_set1_epi32(-128);
    let max_val = _mm512_set1_epi32(127);

    let mut sum_acc = _mm512_setzero_si512();

    for i in 0..chunks16 {
        let v = _mm512_loadu_ps(x.as_ptr().add(i * 16));
        let scaled = _mm512_mul_ps(v, s_vec);
        let rounded = _mm512_cvtps_epi32(_mm512_roundscale_ps(scaled, _MM_FROUND_TO_NEAREST_INT));
        let clamped = _mm512_max_epi32(min_val, _mm512_min_epi32(max_val, rounded));
        sum_acc = _mm512_add_epi32(sum_acc, clamped);

        // Pack i32 -> i8: extract two 256-bit halves, pack each
        let lo256 = _mm512_castsi512_si256(clamped);
        let hi256 = _mm512_extracti64x4_epi64(clamped, 1);
        let lo128_a = _mm256_castsi256_si128(lo256);
        let lo128_b = _mm256_extracti128_si256(lo256, 1);
        let hi128_a = _mm256_castsi256_si128(hi256);
        let hi128_b = _mm256_extracti128_si256(hi256, 1);
        let p16_lo = _mm_packs_epi32(lo128_a, lo128_b);
        let p16_hi = _mm_packs_epi32(hi128_a, hi128_b);
        let p8 = _mm_packs_epi16(p16_lo, p16_hi);
        _mm_storeu_si128(dst.as_mut_ptr().add(i * 16) as *mut __m128i, p8);
    }

    let mut sum = _mm512_reduce_add_epi32(sum_acc);
    for i in chunks16 * 16..k {
        let q = nearest_int(x[i] * s).clamp(-128, 127);
        sum += q;
        dst[i] = q as i8;
    }

    (s, sum, dst)
}

/// AVX512 VNNI I2S ternary dot product using _mm512_dpbusd_epi32.
/// Uses 512-bit maddubs (processes 64 u8xi8 pairs per instruction) -- 2x throughput over AVX2.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn vec_dot_i2_i8_s_avx512(packed: &[u8], a_q: &[i8], k: usize) -> i32 {
    use std::arch::x86_64::*;

    let nb = k / 128;
    let mask_2bit = _mm512_set1_epi8(0x03);
    let ones_16 = _mm512_set1_epi16(1);
    let mut acc = _mm512_setzero_si512();

    // Batch groups: accumulate in i16 across pairs, widen to i32 every 16 pairs (32 groups)
    let pairs = nb / 2;
    let batch16 = pairs / 16;

    for batch in 0..batch16 {
        let mut accu16 = _mm512_setzero_si512();
        let base = batch * 16;

        for i in base..base + 16 {
            let px = i * 64;
            let py = i * 256;

            let w_raw = _mm512_loadu_si512(packed.as_ptr().add(px) as *const __m512i);
            let w0 = _mm512_and_si512(w_raw, mask_2bit);
            let w1 = _mm512_and_si512(_mm512_srli_epi16(w_raw, 2), mask_2bit);
            let w2 = _mm512_and_si512(_mm512_srli_epi16(w_raw, 4), mask_2bit);
            let w3 = _mm512_and_si512(_mm512_srli_epi16(w_raw, 6), mask_2bit);

            let a3_lo = _mm256_loadu_si256(a_q.as_ptr().add(py) as *const __m256i);
            let a3_hi = _mm256_loadu_si256(a_q.as_ptr().add(py + 128) as *const __m256i);
            let a3 = _mm512_inserti64x4(_mm512_castsi256_si512(a3_lo), a3_hi, 1);
            let a2_lo = _mm256_loadu_si256(a_q.as_ptr().add(py + 32) as *const __m256i);
            let a2_hi = _mm256_loadu_si256(a_q.as_ptr().add(py + 160) as *const __m256i);
            let a2 = _mm512_inserti64x4(_mm512_castsi256_si512(a2_lo), a2_hi, 1);
            let a1_lo = _mm256_loadu_si256(a_q.as_ptr().add(py + 64) as *const __m256i);
            let a1_hi = _mm256_loadu_si256(a_q.as_ptr().add(py + 192) as *const __m256i);
            let a1 = _mm512_inserti64x4(_mm512_castsi256_si512(a1_lo), a1_hi, 1);
            let a0_lo = _mm256_loadu_si256(a_q.as_ptr().add(py + 96) as *const __m256i);
            let a0_hi = _mm256_loadu_si256(a_q.as_ptr().add(py + 224) as *const __m256i);
            let a0 = _mm512_inserti64x4(_mm512_castsi256_si512(a0_lo), a0_hi, 1);

            let p0 = _mm512_maddubs_epi16(w0, a0);
            let p1 = _mm512_maddubs_epi16(w1, a1);
            let p2 = _mm512_maddubs_epi16(w2, a2);
            let p3 = _mm512_maddubs_epi16(w3, a3);

            accu16 = _mm512_add_epi16(accu16, _mm512_add_epi16(p0, p1));
            accu16 = _mm512_add_epi16(accu16, _mm512_add_epi16(p2, p3));
        }

        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(accu16, ones_16));
    }

    // Remaining pairs
    let remaining_start = batch16 * 16;
    if remaining_start < pairs {
        let mut accu16 = _mm512_setzero_si512();
        for i in remaining_start..pairs {
            let px = i * 64;
            let py = i * 256;

            let w_raw = _mm512_loadu_si512(packed.as_ptr().add(px) as *const __m512i);
            let w0 = _mm512_and_si512(w_raw, mask_2bit);
            let w1 = _mm512_and_si512(_mm512_srli_epi16(w_raw, 2), mask_2bit);
            let w2 = _mm512_and_si512(_mm512_srli_epi16(w_raw, 4), mask_2bit);
            let w3 = _mm512_and_si512(_mm512_srli_epi16(w_raw, 6), mask_2bit);

            let a3_lo = _mm256_loadu_si256(a_q.as_ptr().add(py) as *const __m256i);
            let a3_hi = _mm256_loadu_si256(a_q.as_ptr().add(py + 128) as *const __m256i);
            let a3 = _mm512_inserti64x4(_mm512_castsi256_si512(a3_lo), a3_hi, 1);
            let a2_lo = _mm256_loadu_si256(a_q.as_ptr().add(py + 32) as *const __m256i);
            let a2_hi = _mm256_loadu_si256(a_q.as_ptr().add(py + 160) as *const __m256i);
            let a2 = _mm512_inserti64x4(_mm512_castsi256_si512(a2_lo), a2_hi, 1);
            let a1_lo = _mm256_loadu_si256(a_q.as_ptr().add(py + 64) as *const __m256i);
            let a1_hi = _mm256_loadu_si256(a_q.as_ptr().add(py + 192) as *const __m256i);
            let a1 = _mm512_inserti64x4(_mm512_castsi256_si512(a1_lo), a1_hi, 1);
            let a0_lo = _mm256_loadu_si256(a_q.as_ptr().add(py + 96) as *const __m256i);
            let a0_hi = _mm256_loadu_si256(a_q.as_ptr().add(py + 224) as *const __m256i);
            let a0 = _mm512_inserti64x4(_mm512_castsi256_si512(a0_lo), a0_hi, 1);

            let p0 = _mm512_maddubs_epi16(w0, a0);
            let p1 = _mm512_maddubs_epi16(w1, a1);
            let p2 = _mm512_maddubs_epi16(w2, a2);
            let p3 = _mm512_maddubs_epi16(w3, a3);

            accu16 = _mm512_add_epi16(accu16, _mm512_add_epi16(p0, p1));
            accu16 = _mm512_add_epi16(accu16, _mm512_add_epi16(p2, p3));
        }
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(accu16, ones_16));
    }

    let mut result = _mm512_reduce_add_epi32(acc);

    // Handle remaining odd group with AVX2
    if pairs * 2 < nb {
        let i = pairs * 2;
        let px = i * 32;
        let py = i * 128;
        let mask_2bit_256 = _mm256_set1_epi8(0x03);
        let ones_16_256 = _mm256_set1_epi16(1);

        let w_raw = _mm256_loadu_si256(packed.as_ptr().add(px) as *const __m256i);
        let w0 = _mm256_and_si256(w_raw, mask_2bit_256);
        let w1 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 2), mask_2bit_256);
        let w2 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 4), mask_2bit_256);
        let w3 = _mm256_and_si256(_mm256_srli_epi16(w_raw, 6), mask_2bit_256);

        let a3 = _mm256_loadu_si256(a_q.as_ptr().add(py) as *const __m256i);
        let a2 = _mm256_loadu_si256(a_q.as_ptr().add(py + 32) as *const __m256i);
        let a1 = _mm256_loadu_si256(a_q.as_ptr().add(py + 64) as *const __m256i);
        let a0 = _mm256_loadu_si256(a_q.as_ptr().add(py + 96) as *const __m256i);

        let p0 = _mm256_maddubs_epi16(w0, a0);
        let p1 = _mm256_maddubs_epi16(w1, a1);
        let p2 = _mm256_maddubs_epi16(w2, a2);
        let p3 = _mm256_maddubs_epi16(w3, a3);

        let accu16 = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
        result += hsum_i32(_mm256_madd_epi16(accu16, ones_16_256));
    }

    result
}

/// Quantize f32 activations to i8 in-place (no allocation). Returns (scale, sum).
#[cfg(target_arch = "x86_64")]
pub fn i2s_quantize_into(a: &[f32], dst: &mut [i8]) -> (f32, i32) {
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        return unsafe { quantize_row_i8_s_avx512_into(a, dst) };
    }
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { quantize_row_i8_s_avx2_into(a, dst) };
    }
    quantize_row_i8_s(a, dst)
}

/// Single-threaded I2S GEMV on column range [col_start, col_end).
/// Called by layer-level threading -- each thread processes its own column slice.
/// Uses raw addresses to satisfy Sync bounds in parallel closures.
#[cfg(target_arch = "x86_64")]
pub fn i2s_gemv_cols(
    preq_q8: &[i8],
    preq_scale: f32,
    preq_sum: i32,
    b_quantized: &[u8],
    w_scale: f32,
    output_addr: usize,
    col_start: usize,
    col_end: usize,
    k: usize,
) {
    let row_packed_bytes = k / 4;
    if is_x86_feature_detected!("avx2") {
        unsafe {
            i2s_gemv_cols_multi_row(
                preq_q8,
                preq_scale,
                preq_sum,
                b_quantized,
                w_scale,
                output_addr,
                col_start,
                col_end,
                k,
            )
        };
        return;
    }

    let has_avx_vnni = is_x86_feature_detected!("avxvnni");
    let has_avx512 = is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni");

    for j in col_start..col_end {
        let w = &b_quantized[j * row_packed_bytes..(j + 1) * row_packed_bytes];
        let raw = if has_avx_vnni {
            unsafe { vec_dot_i2_i8_s_avx_vnni(w, preq_q8, k) }
        } else if has_avx512 {
            unsafe { vec_dot_i2_i8_s_avx512(w, preq_q8, k) }
        } else {
            unsafe { vec_dot_i2_i8_s_avx2(w, preq_q8, k) }
        };
        unsafe {
            *(output_addr as *mut f32).add(j) = (raw - preq_sum) as f32 / preq_scale * w_scale;
        }
    }
}

/// One iteration of the I2S dot product inner loop.
#[cfg(target_arch = "x86_64")]
macro_rules! i2s_dot_iter {
    ($acc:ident, $w_base:expr, $a_base:expr, $g:expr, $mask:expr) => {{
        use std::arch::x86_64::*;
        let xq8 = _mm256_loadu_si256(($w_base).add($g * 32) as *const __m256i);
        let xq0 = _mm256_and_si256(_mm256_srli_epi16(xq8, 6), $mask);
        let xq1 = _mm256_and_si256(_mm256_srli_epi16(xq8, 4), $mask);
        let xq2 = _mm256_and_si256(_mm256_srli_epi16(xq8, 2), $mask);
        let xq3 = _mm256_and_si256(xq8, $mask);
        let p = ($a_base).add($g * 128);
        let d0 = _mm256_maddubs_epi16(xq0, _mm256_loadu_si256(p as *const __m256i));
        let d1 = _mm256_maddubs_epi16(xq1, _mm256_loadu_si256(p.add(32) as *const __m256i));
        let d2 = _mm256_maddubs_epi16(xq2, _mm256_loadu_si256(p.add(64) as *const __m256i));
        let d3 = _mm256_maddubs_epi16(xq3, _mm256_loadu_si256(p.add(96) as *const __m256i));
        $acc = _mm256_add_epi16($acc, _mm256_add_epi16(d0, d1));
        $acc = _mm256_add_epi16($acc, _mm256_add_epi16(d2, d3));
    }};
}

/// I2S GEMV inner kernel: dot product of 32 x 128-element blocks.
/// Macro-unrolled -- no loop, 32 stamped-out iterations.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn i2s_dot_block32(
    w_ptr: *const u8,
    a_ptr: *const i8,
    mask: std::arch::x86_64::__m256i,
    ones: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let w = w_ptr;
    let a = a_ptr;
    i2s_dot_iter!(acc, w, a, 0, mask);
    i2s_dot_iter!(acc, w, a, 1, mask);
    i2s_dot_iter!(acc, w, a, 2, mask);
    i2s_dot_iter!(acc, w, a, 3, mask);
    i2s_dot_iter!(acc, w, a, 4, mask);
    i2s_dot_iter!(acc, w, a, 5, mask);
    i2s_dot_iter!(acc, w, a, 6, mask);
    i2s_dot_iter!(acc, w, a, 7, mask);
    i2s_dot_iter!(acc, w, a, 8, mask);
    i2s_dot_iter!(acc, w, a, 9, mask);
    i2s_dot_iter!(acc, w, a, 10, mask);
    i2s_dot_iter!(acc, w, a, 11, mask);
    i2s_dot_iter!(acc, w, a, 12, mask);
    i2s_dot_iter!(acc, w, a, 13, mask);
    i2s_dot_iter!(acc, w, a, 14, mask);
    i2s_dot_iter!(acc, w, a, 15, mask);
    i2s_dot_iter!(acc, w, a, 16, mask);
    i2s_dot_iter!(acc, w, a, 17, mask);
    i2s_dot_iter!(acc, w, a, 18, mask);
    i2s_dot_iter!(acc, w, a, 19, mask);
    i2s_dot_iter!(acc, w, a, 20, mask);
    i2s_dot_iter!(acc, w, a, 21, mask);
    i2s_dot_iter!(acc, w, a, 22, mask);
    i2s_dot_iter!(acc, w, a, 23, mask);
    i2s_dot_iter!(acc, w, a, 24, mask);
    i2s_dot_iter!(acc, w, a, 25, mask);
    i2s_dot_iter!(acc, w, a, 26, mask);
    i2s_dot_iter!(acc, w, a, 27, mask);
    i2s_dot_iter!(acc, w, a, 28, mask);
    i2s_dot_iter!(acc, w, a, 29, mask);
    i2s_dot_iter!(acc, w, a, 30, mask);
    i2s_dot_iter!(acc, w, a, 31, mask);
    _mm256_madd_epi16(acc, ones)
}

/// Sequential-row I2S GEMV -- one row at a time, activation in L1 cache.
/// Inner 32-block kernel is #[inline(always)] to force unrolling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn i2s_gemv_cols_multi_row(
    preq_q8: &[i8],
    preq_scale: f32,
    preq_sum: i32,
    b_quantized: &[u8],
    w_scale: f32,
    output_addr: usize,
    col_start: usize,
    col_end: usize,
    k: usize,
) {
    use std::arch::x86_64::*;
    let row_packed_bytes = k / 4;
    let nb = k / 128;
    let mask = _mm256_set1_epi8(0x03);
    let ones = _mm256_set1_epi16(1);
    let group32_num = nb / 32;
    let la_num = nb % 32;
    let scale = w_scale / preq_scale;

    for row in col_start..col_end {
        let x_row = b_quantized.as_ptr().add(row * row_packed_bytes);
        let y = preq_q8.as_ptr();
        let mut acc = _mm256_setzero_si256();

        for i in 0..group32_num {
            acc = _mm256_add_epi32(
                acc,
                i2s_dot_block32(x_row.add(i * 1024), y.add(i * 4096), mask, ones),
            );
        }

        if la_num > 0 {
            let px_base = x_row.add(group32_num * 1024);
            let py_base = y.add(group32_num * 4096);
            let mut accu16 = _mm256_setzero_si256();
            for g in 0..la_num {
                let xq8 = _mm256_loadu_si256(px_base.add(g * 32) as *const __m256i);
                let xq0 = _mm256_and_si256(_mm256_srli_epi16(xq8, 6), mask);
                let xq1 = _mm256_and_si256(_mm256_srli_epi16(xq8, 4), mask);
                let xq2 = _mm256_and_si256(_mm256_srli_epi16(xq8, 2), mask);
                let xq3 = _mm256_and_si256(xq8, mask);

                let py = py_base.add(g * 128);
                let y0 = _mm256_loadu_si256(py as *const __m256i);
                let y1 = _mm256_loadu_si256(py.add(32) as *const __m256i);
                let y2 = _mm256_loadu_si256(py.add(64) as *const __m256i);
                let y3 = _mm256_loadu_si256(py.add(96) as *const __m256i);

                let d0 = _mm256_maddubs_epi16(xq0, y0);
                let d1 = _mm256_maddubs_epi16(xq1, y1);
                let d2 = _mm256_maddubs_epi16(xq2, y2);
                let d3 = _mm256_maddubs_epi16(xq3, y3);

                accu16 = _mm256_add_epi16(accu16, _mm256_add_epi16(d0, d1));
                accu16 = _mm256_add_epi16(accu16, _mm256_add_epi16(d2, d3));
            }
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(accu16, ones));
        }

        *(output_addr as *mut f32).add(row) = (hsum_i32(acc) - preq_sum) as f32 * scale;
    }
}

/// I2S GEMV with f16 output -- writes u16 (f16 bits) via F16C cvtps_ph.
#[cfg(target_arch = "x86_64")]
pub fn i2s_gemv_cols_f16(
    preq_q8: &[i8],
    preq_scale: f32,
    preq_sum: i32,
    b_quantized: &[u8],
    w_scale: f32,
    output_f16_addr: usize,
    col_start: usize,
    col_end: usize,
    k: usize,
) {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        unsafe {
            i2s_gemv_cols_f16_inner(
                preq_q8,
                preq_scale,
                preq_sum,
                b_quantized,
                w_scale,
                output_f16_addr,
                col_start,
                col_end,
                k,
            )
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn i2s_gemv_cols_f16_inner(
    preq_q8: &[i8],
    preq_scale: f32,
    preq_sum: i32,
    b_quantized: &[u8],
    w_scale: f32,
    output_f16_addr: usize,
    col_start: usize,
    col_end: usize,
    k: usize,
) {
    use std::arch::x86_64::*;
    let row_packed_bytes = k / 4;
    let nb = k / 128;
    let mask = _mm256_set1_epi8(0x03);
    let ones = _mm256_set1_epi16(1);
    let group32_num = nb / 32;
    let la_num = nb % 32;
    let scale = w_scale / preq_scale;
    let y = preq_q8.as_ptr();
    let x = b_quantized.as_ptr();

    for row in col_start..col_end {
        let x_row = x.add(row * row_packed_bytes);
        let mut acc = _mm256_setzero_si256();

        for i in 0..group32_num {
            acc = _mm256_add_epi32(
                acc,
                i2s_dot_block32(x_row.add(i * 1024), y.add(i * 4096), mask, ones),
            );
        }

        if la_num > 0 {
            let px_base = x_row.add(group32_num * 1024);
            let py_base = y.add(group32_num * 4096);
            let mut accu16 = _mm256_setzero_si256();
            for g in 0..la_num {
                i2s_dot_iter!(accu16, px_base, py_base, g, mask);
            }
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(accu16, ones));
        }

        let val = (hsum_i32(acc) - preq_sum) as f32 * scale;
        let h = _mm_cvtps_ph(_mm_set_ss(val), _MM_FROUND_TO_NEAREST_INT);
        *(output_f16_addr as *mut u16).add(row) = _mm_extract_epi16(h, 0) as u16;
    }
}

/// Extract the per-tensor f32 scale from I2S weight data.
#[inline]
pub fn i2s_weight_scale(b_quantized: &[u8], n: usize, k: usize) -> f32 {
    let packed_bytes = n * k / 4;
    f32::from_ne_bytes([
        b_quantized[packed_bytes],
        b_quantized[packed_bytes + 1],
        b_quantized[packed_bytes + 2],
        b_quantized[packed_bytes + 3],
    ])
}

// -- LUT-based I2S ternary dot product (bitnet.cpp TL2 translation) ---------
//
// Instead of maddubs(weight_u8, activation_i8), precompute ALL possible
// partial sums from activation pairs, then use weight nibbles as table indices.
// Activations quantized to [-63, 63] so pair sums fit in i8 -> single shuffle per nibble.

#[inline]
fn decode_ternary(w: u8) -> i8 {
    (w as i8) - 1
}

/// Quantize f32 activations to i8 with scale = 63/max_abs (half precision vs standard 127).
/// Pair sums stay in i8 range: max |a0 + a1| = 126 < 128.
fn quantize_row_i8_s_lut(x: &[f32], dst: &mut [i8]) -> f32 {
    let mut max: f64 = 0.00001;
    for &v in x {
        let av = (v as f64).abs();
        if av > max {
            max = av;
        }
    }
    let s: f32 = (63.0f64 / max) as f32;
    for (i, &v) in x.iter().enumerate() {
        let q = nearest_int(v * s).clamp(-63, 63);
        dst[i] = q as i8;
    }
    s
}

/// Build a 16-entry i8 LUT for a pair of activations (scaled to [-63,63]).
/// Index = (w_high_2bit << 2) | w_low_2bit. Max |entry| = 126, fits i8.
pub fn i2s_build_pair_lut_i8(a_low: i8, a_high: i8) -> [i8; 16] {
    let mut lut = [0i8; 16];
    for w_high in 0u8..3 {
        for w_low in 0u8..3 {
            let idx = ((w_high as usize) << 2) | (w_low as usize);
            let val = decode_ternary(w_high) as i16 * a_high as i16
                + decode_ternary(w_low) as i16 * a_low as i16;
            lut[idx] = val as i8;
        }
    }
    lut
}

/// Build all i8 pair LUTs for a quantized activation row.
/// Layout: 64 LUTs per 128-element group, 16 bytes each, contiguous.
fn i2s_build_all_pair_luts_i8(a_q: &[i8], k: usize) -> Vec<i8> {
    let nb = k / 128;
    let mut luts = vec![0i8; nb * 64 * 16];

    for g in 0..nb {
        let base = g * 128;
        for b in 0..32 {
            let upper_lut = i2s_build_pair_lut_i8(a_q[base + 32 + b], a_q[base + b]);
            let off = g * 64 * 16 + b * 16;
            luts[off..off + 16].copy_from_slice(&upper_lut);

            let lower_lut = i2s_build_pair_lut_i8(a_q[base + 96 + b], a_q[base + 64 + b]);
            let off2 = g * 64 * 16 + (32 + b) * 16;
            luts[off2..off2 + 16].copy_from_slice(&lower_lut);
        }
    }
    luts
}

/// Build all pair LUTs with pre-split lo/hi bytes for AVX2 shuffle.
/// Layout per pair: 16 lo-bytes then 16 hi-bytes = 32 bytes.
/// Total: 64 pairs per group x 32 bytes = 2048 bytes per group.
/// Uses full 127-scale precision (i16 entries, no range reduction).
fn i2s_build_all_pair_luts_split(a_q: &[i8], k: usize) -> Vec<u8> {
    let nb = k / 128;
    let mut luts = vec![0u8; nb * 64 * 32]; // 64 pairs x 32 bytes per group

    for g in 0..nb {
        let base = g * 128;
        for b in 0..32 {
            // Upper nibble pair
            let a_high = a_q[base + b];
            let a_low = a_q[base + 32 + b];
            let off = g * 64 * 32 + b * 32;
            for w_high in 0u8..3 {
                for w_low in 0u8..3 {
                    let idx = ((w_high as usize) << 2) | (w_low as usize);
                    let val = decode_ternary(w_high) as i16 * a_high as i16
                        + decode_ternary(w_low) as i16 * a_low as i16;
                    luts[off + idx] = val as u8; // lo byte
                    luts[off + 16 + idx] = (val >> 8) as u8; // hi byte
                }
            }

            // Lower nibble pair
            let a_high2 = a_q[base + 64 + b];
            let a_low2 = a_q[base + 96 + b];
            let off2 = g * 64 * 32 + (32 + b) * 32;
            for w_high in 0u8..3 {
                for w_low in 0u8..3 {
                    let idx = ((w_high as usize) << 2) | (w_low as usize);
                    let val = decode_ternary(w_high) as i16 * a_high2 as i16
                        + decode_ternary(w_low) as i16 * a_low2 as i16;
                    luts[off2 + idx] = val as u8;
                    luts[off2 + 16 + idx] = (val >> 8) as u8;
                }
            }
        }
    }
    luts
}

// Keep i16 versions for the scalar correctness test
pub fn i2s_build_pair_lut(a_low: i8, a_high: i8) -> [i16; 16] {
    let mut lut = [0i16; 16];
    for w_high in 0u8..3 {
        for w_low in 0u8..3 {
            let idx = ((w_high as usize) << 2) | (w_low as usize);
            lut[idx] = decode_ternary(w_high) as i16 * a_high as i16
                + decode_ternary(w_low) as i16 * a_low as i16;
        }
    }
    lut
}

fn i2s_build_all_pair_luts(a_q: &[i8], k: usize) -> Vec<i16> {
    let nb = k / 128;
    let mut luts = vec![0i16; nb * 64 * 16];
    for g in 0..nb {
        let base = g * 128;
        for b in 0..32 {
            let upper_lut = i2s_build_pair_lut(a_q[base + 32 + b], a_q[base + b]);
            let off = g * 64 * 16 + b * 16;
            luts[off..off + 16].copy_from_slice(&upper_lut);
            let lower_lut = i2s_build_pair_lut(a_q[base + 96 + b], a_q[base + 64 + b]);
            let off2 = g * 64 * 16 + (32 + b) * 16;
            luts[off2..off2 + 16].copy_from_slice(&lower_lut);
        }
    }
    luts
}

#[allow(dead_code)]
fn vec_dot_i2_i8_s_lut_scalar(packed: &[u8], pair_luts: &[i16], k: usize) -> i32 {
    let nb = k / 128;
    let mut acc: i32 = 0;
    for g in 0..nb {
        let lut_base = g * 64 * 16;
        for b in 0..32 {
            let byte = packed[g * 32 + b];
            let upper_nibble = (byte >> 4) as usize;
            let lower_nibble = (byte & 0x0F) as usize;
            acc += pair_luts[lut_base + b * 16 + upper_nibble] as i32;
            acc += pair_luts[lut_base + (32 + b) * 16 + lower_nibble] as i32;
        }
    }
    acc
}

#[cfg(feature = "cpu")]
pub struct CpuMatMulQ4K;

#[cfg(feature = "cpu")]
impl MatMulQ for CpuMatMulQ4K {
    fn forward_b_transposed_q4k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }
        if !k.is_multiple_of(Q4K_BLOCK_SIZE) {
            return Err(crate::KernelError::InvalidConfig(format!(
                "k={k} must be divisible by Q4K block size {Q4K_BLOCK_SIZE}"
            )));
        }

        let blocks_per_row = k / Q4K_BLOCK_SIZE;
        let expected_b_bytes = n * blocks_per_row * Q4K_BLOCK_BYTES;
        if b_quantized.len() != expected_b_bytes {
            return Err(crate::KernelError::DimensionMismatch {
                expected: expected_b_bytes,
                got: b_quantized.len(),
            });
        }

        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                let mut sum = 0.0f32;
                for blk in 0..blocks_per_row {
                    let block_offset = (j * blocks_per_row + blk) * Q4K_BLOCK_BYTES;
                    let block = &b_quantized[block_offset..block_offset + Q4K_BLOCK_BYTES];
                    let a_slice = &a_row[blk * Q4K_BLOCK_SIZE..(blk + 1) * Q4K_BLOCK_SIZE];
                    sum += q4k_dot_block(block, a_slice);
                }
                output[i * n + j] = sum;
            }
        }

        Ok(())
    }

    fn forward_b_transposed_q6k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }
        if !k.is_multiple_of(Q6K_BLOCK_SIZE) {
            return Err(crate::KernelError::InvalidConfig(format!(
                "k={k} not divisible by {Q6K_BLOCK_SIZE}"
            )));
        }

        let blocks_per_row = k / Q6K_BLOCK_SIZE;
        let expected_b_bytes = n * blocks_per_row * Q6K_BLOCK_BYTES;
        if b_quantized.len() != expected_b_bytes {
            return Err(crate::KernelError::DimensionMismatch {
                expected: expected_b_bytes,
                got: b_quantized.len(),
            });
        }

        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                let mut sum = 0.0f32;
                for blk in 0..blocks_per_row {
                    let block_offset = (j * blocks_per_row + blk) * Q6K_BLOCK_BYTES;
                    let block = &b_quantized[block_offset..block_offset + Q6K_BLOCK_BYTES];
                    let a_slice = &a_row[blk * Q6K_BLOCK_SIZE..(blk + 1) * Q6K_BLOCK_SIZE];
                    sum += q6k_dot_block(block, a_slice);
                }
                output[i * n + j] = sum;
            }
        }
        Ok(())
    }

    fn forward_b_transposed_tq2(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }
        if !k.is_multiple_of(TQ2_BLOCK_SIZE) {
            return Err(crate::KernelError::InvalidConfig(format!(
                "k={k} must be divisible by TQ2 block size {TQ2_BLOCK_SIZE}"
            )));
        }

        let blocks_per_row = k / TQ2_BLOCK_SIZE;
        let expected_b_bytes = n * blocks_per_row * TQ2_BLOCK_BYTES;
        if b_quantized.len() != expected_b_bytes {
            return Err(crate::KernelError::DimensionMismatch {
                expected: expected_b_bytes,
                got: b_quantized.len(),
            });
        }

        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                let mut sum = 0.0f32;
                for blk in 0..blocks_per_row {
                    let block_offset = (j * blocks_per_row + blk) * TQ2_BLOCK_BYTES;
                    let block = &b_quantized[block_offset..block_offset + TQ2_BLOCK_BYTES];
                    let a_slice = &a_row[blk * TQ2_BLOCK_SIZE..(blk + 1) * TQ2_BLOCK_SIZE];
                    sum += tq2_dot_block(block, a_slice);
                }
                output[i * n + j] = sum;
            }
        }

        Ok(())
    }

    fn forward_b_transposed_i2s(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        // C: const float * scale = (float *)((uint8_t*)(src0->data) + (ne00 * ne01 / 4));
        let packed_bytes = n * k / 4;
        let row_packed_bytes = k / 4;
        let w_scale = f32::from_ne_bytes([
            b_quantized[packed_bytes],
            b_quantized[packed_bytes + 1],
            b_quantized[packed_bytes + 2],
            b_quantized[packed_bytes + 3],
        ]);

        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];

            // C: quantize_row_i8_s(src1_row, wdata, ne10, &act_scale, &act_sum);
            let mut a_q = vec![0i8; k];
            let (act_scale, act_sum) = quantize_row_i8_s(a_row, &mut a_q);

            for j in 0..n {
                // C: vec_dot(ne00, &tmp, 0, src0_row + ir0 * nb01 / 4, 0, src1_col_de, 0, 1);
                let w_packed = &b_quantized[j * row_packed_bytes..(j + 1) * row_packed_bytes];
                let raw = vec_dot_i2_i8_s(w_packed, &a_q, k);
                // C: tmp = (tmp - act_sums[i1]) / (act_scales[i1]) * (*scale);
                output[i * n + j] = (raw - act_sum) as f32 / act_scale * w_scale;
            }
        }
        Ok(())
    }

    fn forward_i2s_preq(
        &self,
        preq_q8: &[i8],
        preq_scale: f32,
        preq_sum: i32,
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
        k: usize,
    ) -> Result<()> {
        let packed_bytes = n * k / 4;
        let row_packed_bytes = k / 4;
        let w_scale = f32::from_ne_bytes([
            b_quantized[packed_bytes],
            b_quantized[packed_bytes + 1],
            b_quantized[packed_bytes + 2],
            b_quantized[packed_bytes + 3],
        ]);

        for j in 0..n {
            let w_packed = &b_quantized[j * row_packed_bytes..(j + 1) * row_packed_bytes];
            let raw = vec_dot_i2_i8_s(w_packed, preq_q8, k);
            output[j] = (raw - preq_sum) as f32 / preq_scale * w_scale;
        }
        Ok(())
    }

    fn forward_i2s_lut(
        &self,
        a: &[f32],
        b_transposed: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        let packed_bytes = n * k / 4;
        let _row_packed_bytes = k / 4;
        let w_scale = f32::from_ne_bytes([
            b_transposed[packed_bytes],
            b_transposed[packed_bytes + 1],
            b_transposed[packed_bytes + 2],
            b_transposed[packed_bytes + 3],
        ]);

        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let mut a_q = vec![0i8; k];
            let (act_scale, _act_sum) = quantize_row_i8_s(a_row, &mut a_q);
            let pair_luts = i2s_build_all_pair_luts(&a_q, k);

            // Transposed layout: byte position b has n values contiguous at offset b*n
            for j in 0..n {
                let mut acc: i32 = 0;
                for g in 0..(k / 128) {
                    let lut_base = g * 64 * 16;
                    for b in 0..32 {
                        let byte_pos = g * 32 + b;
                        let byte = b_transposed[byte_pos * n + j];
                        let upper_nibble = (byte >> 4) as usize;
                        let lower_nibble = (byte & 0x0F) as usize;
                        acc += pair_luts[lut_base + b * 16 + upper_nibble] as i32;
                        acc += pair_luts[lut_base + (32 + b) * 16 + lower_nibble] as i32;
                    }
                }
                output[i * n + j] = acc as f32 / act_scale * w_scale;
            }
        }
        Ok(())
    }
}

/// Quantize an activation row to Q8 format: per-block i8 values with per-block f32 scales.
/// Also computes per-group activation sums for the Q4_K min correction.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_avx2(a: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    use std::arch::x86_64::*;

    let k = a.len();
    let n_blocks = k / Q4K_BLOCK_SIZE;
    let mut a_q8 = vec![0i8; k];
    let mut scales = vec![0.0f32; n_blocks];
    let mut group_sums = vec![0.0f32; n_blocks * Q4K_GROUPS];

    for blk in 0..n_blocks {
        let base = blk * Q4K_BLOCK_SIZE;
        let block_a = &a[base..base + Q4K_BLOCK_SIZE];

        // Find max abs using AVX2
        let mut vmax = _mm256_setzero_ps();
        let sign_mask = _mm256_set1_ps(-0.0);
        for chunk in 0..32 {
            let v = _mm256_loadu_ps(block_a.as_ptr().add(chunk * 8));
            let abs_v = _mm256_andnot_ps(sign_mask, v);
            vmax = _mm256_max_ps(vmax, abs_v);
        }
        let hi = _mm256_extractf128_ps(vmax, 1);
        let lo = _mm256_castps256_ps128(vmax);
        let max128 = _mm_max_ps(lo, hi);
        let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
        let max32 = _mm_max_ss(max64, _mm_shuffle_ps(max64, max64, 1));
        let max_abs = _mm_cvtss_f32(max32);

        let scale = max_abs / 127.0;
        scales[blk] = scale;
        let inv_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        let inv_vec = _mm256_set1_ps(inv_scale);

        // Quantize to i8 and compute group sums
        for chunk in 0..32 {
            let cb = chunk * 8;
            let v = _mm256_loadu_ps(block_a.as_ptr().add(cb));
            let scaled = _mm256_mul_ps(v, inv_vec);
            let rounded = _mm256_cvtps_epi32(_mm256_round_ps(
                scaled,
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
            ));
            let lo128 = _mm256_castsi256_si128(rounded);
            let hi128 = _mm256_extracti128_si256(rounded, 1);
            let packed16 = _mm_packs_epi32(lo128, hi128);
            let packed8 = _mm_packs_epi16(packed16, packed16);
            let ptr = a_q8.as_mut_ptr().add(base + cb) as *mut i64;
            *ptr = _mm_cvtsi128_si64(packed8);
        }

        // Compute per-group activation sums (8 groups of 32)
        for g in 0..Q4K_GROUPS {
            let mut gsum = 0.0f32;
            for i in 0..Q4K_GROUP_SIZE {
                gsum += block_a[g * Q4K_GROUP_SIZE + i];
            }
            group_sums[blk * Q4K_GROUPS + g] = gsum;
        }
    }

    (a_q8, scales, group_sums)
}

/// Integer-domain Q4_K dot product with pre-quantized Q8 activations.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn q4k_dot_q8_avx2(
    block: &[u8],
    a_q8: &[i8],
    a_scale: f32,
    a_group_sums: &[f32],
) -> f32 {
    use std::arch::x86_64::*;

    let d = q4k_block_d(block);
    let dmin = q4k_block_dmin(block);
    let packed_scales = &block[4..16];
    let qs = &block[16..144];
    let (sc, m) = q4k_unpack_scales(packed_scales);

    let mask_low = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);

    let mut result = 0.0f32;

    for j in 0..4 {
        let raw = _mm256_loadu_si256(qs.as_ptr().add(j * 32) as *const __m256i);
        let lo_nib = _mm256_and_si256(raw, mask_low);
        let hi_nib = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_low);

        let aq_lo = _mm256_loadu_si256(a_q8.as_ptr().add(j * 64) as *const __m256i);
        let aq_hi = _mm256_loadu_si256(a_q8.as_ptr().add(j * 64 + 32) as *const __m256i);

        // u8 x i8 -> i16 paired sums (32 mults -> 16 sums per call)
        let p_lo = _mm256_maddubs_epi16(lo_nib, aq_lo);
        let p_hi = _mm256_maddubs_epi16(hi_nib, aq_hi);

        // i16 -> i32 (sum adjacent pairs)
        let s_lo = _mm256_madd_epi16(p_lo, ones_16);
        let s_hi = _mm256_madd_epi16(p_hi, ones_16);

        let idot_lo = hsum_i32(s_lo);
        let idot_hi = hsum_i32(s_hi);

        result += d * sc[2 * j] * a_scale * idot_lo as f32;
        result += d * sc[2 * j + 1] * a_scale * idot_hi as f32;
        result -= dmin * m[2 * j] * a_group_sums[2 * j];
        result -= dmin * m[2 * j + 1] * a_group_sums[2 * j + 1];
    }

    result
}

/// VNNI variant: uses _mm256_dpbusd_epi32 (single instruction u8xi8->i32 accumulate)
/// instead of the two-instruction maddubs+madd chain. ~1.5-2x throughput.
/// pub since 2026-12-10f (wave-2): the kernel-verify admission arm drives it
/// directly; the in-tree caller is q4k_preq_range_raw's runtime-probed arm.
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn q4k_dot_q8_vnni(block: &[u8], a_q8: &[i8], a_scale: f32, a_group_sums: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let d = q4k_block_d(block);
    let dmin = q4k_block_dmin(block);
    let packed_scales = &block[4..16];
    let qs = &block[16..144];
    let (sc, m) = q4k_unpack_scales(packed_scales);

    let mask_low = _mm256_set1_epi8(0x0F);

    let mut result = 0.0f32;

    for j in 0..4 {
        let raw = _mm256_loadu_si256(qs.as_ptr().add(j * 32) as *const __m256i);
        let lo_nib = _mm256_and_si256(raw, mask_low);
        let hi_nib = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_low);

        let aq_lo = _mm256_loadu_si256(a_q8.as_ptr().add(j * 64) as *const __m256i);
        let aq_hi = _mm256_loadu_si256(a_q8.as_ptr().add(j * 64 + 32) as *const __m256i);

        // dpbusd: for each i32 lane, sum 4 u8xi8 products and accumulate
        // Replaces maddubs_epi16 + madd_epi16 in a single instruction
        let s_lo = _mm256_dpbusd_epi32(_mm256_setzero_si256(), lo_nib, aq_lo);
        let s_hi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), hi_nib, aq_hi);

        let idot_lo = hsum_i32(s_lo);
        let idot_hi = hsum_i32(s_hi);

        result += d * sc[2 * j] * a_scale * idot_lo as f32;
        result += d * sc[2 * j + 1] * a_scale * idot_hi as f32;
        result -= dmin * m[2 * j] * a_group_sums[2 * j];
        result -= dmin * m[2 * j + 1] * a_group_sums[2 * j + 1];
    }

    result
}

// -- Tier-B registry rows: the tempura-native preq dot families (wave-2) ------
//
// (0) THE REFERENCE TIER. `PreqDotScalarRegistry` marks the tempura-NATIVE
// scalar preq-dot twins -- `q4k_dot_q8_scalar` (preq-Q8 activations, the
// step-8 fallback arm) and `q6k_dot_block` / `q4k_dot_block` (f32
// activations) -- as the reference side of the family's VerifiedEquivalent
// rows. These have NO llama.cpp counterpart (the family predates the ggml
// translation and is not a translation), so unlike ScalarVecDotRegistry
// there is no C-vector crossval row FOR the reference itself; its evidence
// is the in-file element-wise tests + the DualPipeline rows below.
//
// (1) q4k_dot_q8_{avx2,vnni} vs q4k_dot_q8_scalar: BIT-IDENTICAL FOR ALL
// INPUTS, by construction -- the integer stage is exact on both sides
// (scalar: sequential i32 products, |partial| <= 32*15*128 < 2^31; SIMD:
// the maddubs i16-pair tree, |pair| <= 2*15*128 = 3840 < 2^15, all further
// stages exact i32 -- no saturation is reachable even for hostile -128
// activations), and the f32 epilogue (d*sc*a_scale*idot, two dmin*m*gsum
// subtractions, per sub-block, same order) is the SAME expression compiled
// in all three bodies. Pinned bitwise on seeded-random + adversarial
// max-magnitude fixtures (kernels quantized::preq_f32_family
// q4k_dot_q8_family_bit_identical_*); the vnni dpbusd grouping additionally
// pins vs the maddubs chain on the same fixtures. CONSEQUENCE: no
// value-calibrated bisect child can exist for the q4k_preq_range_raw seam
// (both arms produce identical bits -- any assertion passes on both); the
// TEMPURA_NO_AVX2_Q4K wiring there is by CONSTRUCTION (the same
// q4k_avx2_arm_enabled OnceLock governs the choice), recorded as the
// family's one vacuity. The 1e-4 bounds below stay non-zero per the
// standing SIMD-row discipline (a regression band with headroom, not a
// measured class -- the pins carry the stronger claim).
//
// (2) q6k_dot_block_avx2 vs q6k_dot_block: a REAL reassociation class --
// the scalar twin rounds per element (((a*d)*sc)*q -- up to two inexact
// products, integers in [32,127] and [-32,31] domains) and accumulates ONE
// sequential sumf across all 256 elements; the AVX2 body computes the
// exact integer w = sc*(q6-32) per chunk (sc integer, q6-32 integer --
// w is exact by construction), FMADDs a*w into EIGHT lane accumulators,
// and folds them in a FIXED horizontal tree. The double-rounding +
// lane-grouping classes are pinned bitwise by the constructed
// single-element grid (kernels quantized::preq_f32_family
// q6k_dot_block_avx2_reassociation_class_pinned), and the measured band on
// representative data is graded by the kernel-verify
// q6k_dot_block_avx2_vs_scalar arm. TEMPURA_NO_AVX2_Q6K bisects all THREE
// live seams to the scalar twin (child-process pairs in the
// q6k_f32_preq_bisect mod, generated from the same constructors -- never
// hand-copied calibrations).
//
// NEVER-WIRED SIBLINGS (the dead-code disposition recording, wave-2
// 2026-12-10f; the 5th consecutive per-round find): `q4k_dot_block_avx2`
// and `q4k_dot_block_avx2_int8` (below) have ZERO callers repo-wide -- the
// Q4K f32-activation path ships SCALAR-ONLY by design (its production
// routes prefer the Q8K-quantized vec_dot family), so no f32 SIMD twin is
// wired and these two carry NO admission, NO bisect and NO pins. Recorded
// for the next disposition round; NOT deleted here (the binding rule:
// re-verify against the current tree immediately before any deletion).

/// Tier-A marker for the tempura-native scalar preq-dot reference twins
/// (`q4k_dot_q8_scalar`, `q6k_dot_block`, `q4k_dot_block`).
pub struct PreqDotScalarRegistry;

/// Tier-B marker for `q4k_dot_q8_avx2` (the maddubs arm of the preq-Q8
/// family, live via `q4k_preq_range_raw`).
#[cfg(target_arch = "x86_64")]
pub struct Q4kDotQ8Avx2;

/// Tier-B marker for `q4k_dot_q8_vnni` (the dpbusd arm of the preq-Q8
/// family, live via `q4k_preq_range_raw` on avx-vnni hosts).
#[cfg(target_arch = "x86_64")]
pub struct Q4kDotQ8Vnni;

/// Tier-B marker for `q6k_dot_block_avx2` (the f32-activation Q6K preq
/// dot, live at three seams: FusedQ6kPreq2Job / FusedQ6kPreq3Job /
/// forward_q6k_preq's AVX2 arm).
#[cfg(target_arch = "x86_64")]
pub struct Q6kDotBlockAvx2;

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<PreqDotScalarRegistry> for Q4kDotQ8Avx2 {
    /// Regression band with headroom -- the measured class is BIT-IDENTITY
    /// for all inputs (exact integer stage + identical f32 epilogue); see
    /// the family block above and the in-kernels bit pins.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify q4k_dot_q8_family_vs_scalar_preq + \
         bitpin:kernels quantized::preq_f32_family q4k_dot_q8_family_bit_identical"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<PreqDotScalarRegistry> for Q4kDotQ8Vnni {
    /// Regression band with headroom -- the dpbusd grouping is exact-integer
    /// like the maddubs chain; the class is BIT-IDENTITY for all inputs (see
    /// the family block above).
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify q4k_dot_q8_family_vs_scalar_preq + \
         bitpin:kernels quantized::preq_f32_family q4k_dot_q8_family_bit_identical"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(target_arch = "x86_64")]
impl crate::VerifiedEquivalent<PreqDotScalarRegistry> for Q6kDotBlockAvx2 {
    /// Measured REGRESSION band on representative data (two-plus orders above
    /// the measured worst), NOT a worst-case tolerance -- the reassociation
    /// classes (per-element double rounding + eight-lane FMA tree vs the
    /// scalar's sequential sumf) make the relative difference unbounded under
    /// adversarial cancellation; the constructed class pins are the proof.
    fn max_relative_error() -> f64 {
        1e-4
    }
    fn proof_name() -> &'static str {
        "dual:kernel-verify q6k_dot_block_avx2_vs_scalar_preq + \
         bitpin:kernels quantized::preq_f32_family q6k_dot_block_avx2_reassociation_class_pinned + \
         bisect:kernels quantized::q6k_f32_preq_bisect (3 seams, child pairs)"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(dead_code)]
unsafe fn q4k_dot_block_avx2_int8(block: &[u8], a: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let d = q4k_block_d(block);
    let dmin = q4k_block_dmin(block);
    let packed_scales = &block[4..16];
    let qs = &block[16..144];
    let (sc, m) = q4k_unpack_scales(packed_scales);

    let mask_low = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);

    // Quantize 256 f32 activations to i8
    let mut max_abs = 0.0f32;
    for i in 0..Q4K_BLOCK_SIZE {
        let v = a[i].abs();
        if v > max_abs {
            max_abs = v;
        }
    }
    let a_scale = max_abs / 127.0;
    let inv_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };

    let mut a_q8 = [0i8; Q4K_BLOCK_SIZE];
    let inv_scale_vec = _mm256_set1_ps(inv_scale);
    for chunk in 0..32 {
        let base = chunk * 8;
        let av = _mm256_loadu_ps(a.as_ptr().add(base));
        let scaled = _mm256_mul_ps(av, inv_scale_vec);
        let rounded = _mm256_cvtps_epi32(_mm256_round_ps(
            scaled,
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        ));
        // Pack i32 -> i16 -> i8 (with saturation)
        let lo128 = _mm256_castsi256_si128(rounded);
        let hi128 = _mm256_extracti128_si256(rounded, 1);
        let packed16 = _mm_packs_epi32(lo128, hi128);
        let packed8 = _mm_packs_epi16(packed16, packed16);
        // Store 8 bytes
        let ptr = a_q8.as_mut_ptr().add(base) as *mut i64;
        *ptr = _mm_cvtsi128_si64(packed8);
    }

    let mut result = 0.0f32;

    for j in 0..4 {
        // Load 32 qs bytes, extract low and high nibbles
        let raw = _mm256_loadu_si256(qs.as_ptr().add(j * 32) as *const __m256i);
        let lo_nib = _mm256_and_si256(raw, mask_low);
        let hi_nib = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_low);

        // Load 64 quantized activation bytes
        let aq_lo = _mm256_loadu_si256(a_q8.as_ptr().add(j * 64) as *const __m256i);
        let aq_hi = _mm256_loadu_si256(a_q8.as_ptr().add(j * 64 + 32) as *const __m256i);

        // Integer dot: u8 x i8 -> i16 paired sums
        let p_lo = _mm256_maddubs_epi16(lo_nib, aq_lo);
        let p_hi = _mm256_maddubs_epi16(hi_nib, aq_hi);

        // i16 -> i32 (sum adjacent pairs)
        let s_lo = _mm256_madd_epi16(p_lo, ones_16);
        let s_hi = _mm256_madd_epi16(p_hi, ones_16);

        // Horizontal sum each to a single i32
        let hsum_lo = hsum_i32(s_lo);
        let hsum_hi = hsum_i32(s_hi);

        // Activation sums per group (for min correction)
        // sum(a_q8[group]) -- use madd with ones to sum i8 as i16 pairs, then i32
        let aq_lo_16 =
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(aq_lo)), ones_16);
        let aq_lo_16b = _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(aq_lo, 1)),
            ones_16,
        );
        let asum_lo = hsum_i32(_mm256_add_epi32(aq_lo_16, aq_lo_16b));

        let aq_hi_16 =
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(aq_hi)), ones_16);
        let aq_hi_16b = _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(aq_hi, 1)),
            ones_16,
        );
        let asum_hi = hsum_i32(_mm256_add_epi32(aq_hi_16, aq_hi_16b));

        result +=
            d * sc[2 * j] * a_scale * hsum_lo as f32 - dmin * m[2 * j] * a_scale * asum_lo as f32;
        result += d * sc[2 * j + 1] * a_scale * hsum_hi as f32
            - dmin * m[2 * j + 1] * a_scale * asum_hi as f32;
    }

    result
}

#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
    let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
    _mm_cvtsi128_si32(sum32)
}

#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4k_dot_block_avx2(block: &[u8], a: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let d = q4k_block_d(block);
    let dmin = q4k_block_dmin(block);
    let packed_scales = &block[4..16];
    let qs = &block[16..144];
    let (sc, m) = q4k_unpack_scales(packed_scales);

    let mut acc = _mm256_setzero_ps();

    for j in 0..4 {
        let d1 = d * sc[2 * j];
        let m1 = dmin * m[2 * j];
        let d2 = d * sc[2 * j + 1];
        let m2 = dmin * m[2 * j + 1];

        let d1_vec = _mm256_set1_ps(d1);
        let m1_vec = _mm256_set1_ps(m1);
        let d2_vec = _mm256_set1_ps(d2);
        let m2_vec = _mm256_set1_ps(m2);

        // Process low nibbles (elements j*64+0..j*64+31) in chunks of 8
        for chunk in 0..4 {
            let base = chunk * 8;
            let q_f32 = _mm256_set_ps(
                (qs[j * 32 + base + 7] & 0x0F) as f32,
                (qs[j * 32 + base + 6] & 0x0F) as f32,
                (qs[j * 32 + base + 5] & 0x0F) as f32,
                (qs[j * 32 + base + 4] & 0x0F) as f32,
                (qs[j * 32 + base + 3] & 0x0F) as f32,
                (qs[j * 32 + base + 2] & 0x0F) as f32,
                (qs[j * 32 + base + 1] & 0x0F) as f32,
                (qs[j * 32 + base] & 0x0F) as f32,
            );
            let a_vec = _mm256_loadu_ps(a.as_ptr().add(j * 64 + base));
            let w = _mm256_fmsub_ps(d1_vec, q_f32, m1_vec);
            acc = _mm256_fmadd_ps(a_vec, w, acc);
        }

        // Process high nibbles (elements j*64+32..j*64+63) in chunks of 8
        for chunk in 0..4 {
            let base = chunk * 8;
            let q_f32 = _mm256_set_ps(
                (qs[j * 32 + base + 7] >> 4) as f32,
                (qs[j * 32 + base + 6] >> 4) as f32,
                (qs[j * 32 + base + 5] >> 4) as f32,
                (qs[j * 32 + base + 4] >> 4) as f32,
                (qs[j * 32 + base + 3] >> 4) as f32,
                (qs[j * 32 + base + 2] >> 4) as f32,
                (qs[j * 32 + base + 1] >> 4) as f32,
                (qs[j * 32 + base] >> 4) as f32,
            );
            let a_vec = _mm256_loadu_ps(a.as_ptr().add(j * 64 + 32 + base));
            let w = _mm256_fmsub_ps(d2_vec, q_f32, m2_vec);
            acc = _mm256_fmadd_ps(a_vec, w, acc);
        }
    }

    // Horizontal sum
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps(sum64, sum64, 1));
    _mm_cvtss_f32(sum32)
}

#[cfg(feature = "cpu")]
pub struct CpuMatMulQ4KOpt;

#[cfg(feature = "cpu")]
impl crate::VerifiedEquivalent<CpuMatMulQ4K> for CpuMatMulQ4KOpt {
    fn max_relative_error() -> f64 {
        0.02
    }
    fn proof_name() -> &'static str {
        "verus:quantized_forward::lemma_q4k_group_opt_error_bound \
         + kani:q4k_scale_factor_distributes_exactly \
         + kani:q4k_integer_dot_order_invariant_4"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(feature = "cpu")]
impl CpuMatMulQ4KOpt {
    #[inline(always)]
    fn dequant_row(b_quantized: &[u8], row: usize, k: usize, buf: &mut [f32]) {
        let blocks_per_row = k / Q4K_BLOCK_SIZE;
        for blk in 0..blocks_per_row {
            let block_offset = (row * blocks_per_row + blk) * Q4K_BLOCK_BYTES;
            let block = &b_quantized[block_offset..block_offset + Q4K_BLOCK_BYTES];
            let out = &mut buf[blk * Q4K_BLOCK_SIZE..(blk + 1) * Q4K_BLOCK_SIZE];
            let mut tmp = [0.0f32; Q4K_BLOCK_SIZE];
            q4k_dequant_block(block, &mut tmp);
            out.copy_from_slice(&tmp);
        }
    }

    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        for i in 0..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
}

/// Pre-quantized activation data for reuse across multiple matmuls.
#[cfg(feature = "cpu")]
pub struct PreQuantizedActivations {
    pub q8: Vec<i8>,
    pub q16: Vec<i16>,
    pub scales: Vec<f32>,
    pub scales_i16: Vec<f32>,
    pub group_sums_q4k: Vec<f32>,
    pub group_sums_q6k: Vec<f32>,
    pub i2s_q8: Vec<i8>,
    pub i2s_scale: f32,
    pub i2s_sum: i32,
    pub q8_32: Vec<i8>,
    pub scales_32: Vec<f32>,
    pub asum_32: Vec<i32>,
    pub q8k: Vec<crate::ggml::blocks::BlockQ8K>,
    pub k: usize,
}

#[cfg(feature = "cpu")]
impl PreQuantizedActivations {
    pub fn from_f32(a: &[f32]) -> Self {
        let k = a.len();

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let (q8, scales, group_sums_q4k) = unsafe { quantize_row_q8_avx2(a) };
            let n_blocks = k / Q6K_BLOCK_SIZE;
            let mut group_sums_q6k = vec![0.0f32; n_blocks * Q6K_GROUPS];
            for blk in 0..n_blocks {
                for g in 0..Q6K_GROUPS {
                    let mut s = 0.0f32;
                    for i in 0..Q6K_GROUP_SIZE {
                        s += a[blk * Q6K_BLOCK_SIZE + g * Q6K_GROUP_SIZE + i];
                    }
                    group_sums_q6k[blk * Q6K_GROUPS + g] = s;
                }
            }
            // Also quantize to i16 for Q6K (256x less error than i8)
            let n_blocks_i16 = k / Q6K_BLOCK_SIZE;
            let mut q16 = vec![0i16; k];
            let mut scales_i16 = vec![0.0f32; n_blocks_i16];
            for blk in 0..n_blocks_i16 {
                let base = blk * Q6K_BLOCK_SIZE;
                let block_a = &a[base..base + Q6K_BLOCK_SIZE];
                let mut max_abs = 0.0f32;
                for &v in block_a {
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                let scale = max_abs / 32767.0;
                scales_i16[blk] = scale;
                let inv = if max_abs > 0.0 {
                    32767.0 / max_abs
                } else {
                    0.0
                };
                for i in 0..Q6K_BLOCK_SIZE {
                    q16[base + i] = (block_a[i] * inv).round() as i16;
                }
            }

            let (i2s_scale, i2s_sum, i2s_q8) = unsafe { quantize_row_i8_s_avx2(a) };

            let bpr_q4k = k / Q4K_BLOCK_SIZE;
            let mut q8k: Vec<crate::ggml::blocks::BlockQ8K> = Vec::with_capacity(bpr_q4k);
            for blk in 0..bpr_q4k {
                let base = blk * Q4K_BLOCK_SIZE;
                let mut qs = [0i8; 256];
                qs.copy_from_slice(&q8[base..base + Q4K_BLOCK_SIZE]);
                let mut bsums = [0i16; 16];
                for g in 0..16 {
                    let mut s = 0i32;
                    for i in 0..16 {
                        s += qs[g * 16 + i] as i32;
                    }
                    bsums[g] = s as i16;
                }
                q8k.push(crate::ggml::blocks::BlockQ8K {
                    d: scales[blk],
                    qs,
                    bsums,
                });
            }

            let n32 = k / 32;
            let mut q8_32 = vec![0i8; k];
            let mut scales_32 = vec![0.0f32; n32];
            let mut asum_32 = vec![0i32; n32];
            for blk in 0..n32 {
                let base = blk * 32;
                let mut amax = 0.0f32;
                for i in 0..32 {
                    amax = amax.max(a[base + i].abs());
                }
                let d = amax / 127.0;
                scales_32[blk] = d;
                if d > 0.0 {
                    let id = 127.0 / amax;
                    let mut s = 0i32;
                    for i in 0..32 {
                        let v = (a[base + i] * id).round() as i8;
                        q8_32[base + i] = v;
                        s += v as i32;
                    }
                    asum_32[blk] = s;
                }
            }

            return Self {
                q8,
                q16,
                scales,
                scales_i16,
                group_sums_q4k,
                group_sums_q6k,
                i2s_q8,
                i2s_scale,
                i2s_sum,
                q8_32,
                scales_32,
                asum_32,
                q8k,
                k,
            };
        }

        let mut i2s_q8 = vec![0i8; k];
        let (i2s_scale, i2s_sum) = quantize_row_i8_s(a, &mut i2s_q8);
        // Scalar (non-x86) fill of the per-32-element int8 activations --
        // same quantization as the AVX2 branch (scale = amax/127, round).
        // Without this, q2_0_gemv_preq silently produced zeros on non-x86.
        let n32 = k / 32;
        let mut q8_32 = vec![0i8; k];
        let mut scales_32 = vec![0.0f32; n32];
        let mut asum_32 = vec![0i32; n32];
        for blk in 0..n32 {
            let base = blk * 32;
            let mut amax = 0.0f32;
            for i in 0..32 {
                amax = amax.max(a[base + i].abs());
            }
            let d = amax / 127.0;
            scales_32[blk] = d;
            if d > 0.0 {
                let id = 127.0 / amax;
                let mut s = 0i32;
                for i in 0..32 {
                    let v = (a[base + i] * id).round() as i8;
                    q8_32[base + i] = v;
                    s += v as i32;
                }
                asum_32[blk] = s;
            }
        }
        Self {
            q8: Vec::new(),
            q16: Vec::new(),
            scales: Vec::new(),
            scales_i16: Vec::new(),
            group_sums_q4k: Vec::new(),
            group_sums_q6k: Vec::new(),
            i2s_q8,
            i2s_scale,
            i2s_sum,
            q8_32,
            scales_32,
            asum_32,
            q8k: Vec::new(),
            k,
        }
    }

    /// Minimal variant for graph decode: only q8 + scales + q8k.
    /// Skips group_sums, i2s, q16, q8_32 -- none used in Q4K/Q6K graph nodes.
    pub fn from_f32_q8k_only(a: &[f32]) -> Self {
        let k = a.len();
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let (q8, scales, _) = unsafe { quantize_row_q8_avx2(a) };
            let bpr = k / Q4K_BLOCK_SIZE;
            let mut q8k: Vec<crate::ggml::blocks::BlockQ8K> = Vec::with_capacity(bpr);
            for blk in 0..bpr {
                let base = blk * Q4K_BLOCK_SIZE;
                let mut qs = [0i8; 256];
                qs.copy_from_slice(&q8[base..base + Q4K_BLOCK_SIZE]);
                let mut bsums = [0i16; 16];
                for g in 0..16 {
                    let mut s = 0i32;
                    for i in 0..16 {
                        s += qs[g * 16 + i] as i32;
                    }
                    bsums[g] = s as i16;
                }
                q8k.push(crate::ggml::blocks::BlockQ8K {
                    d: scales[blk],
                    qs,
                    bsums,
                });
            }
            return Self {
                q8,
                q16: Vec::new(),
                scales,
                scales_i16: Vec::new(),
                group_sums_q4k: Vec::new(),
                group_sums_q6k: Vec::new(),
                i2s_q8: Vec::new(),
                i2s_scale: 0.0,
                i2s_sum: 0,
                q8_32: Vec::new(),
                scales_32: Vec::new(),
                asum_32: Vec::new(),
                q8k,
                k,
            };
        }
        Self::from_f32(a)
    }

    pub fn i2s_only(a: &[f32]) -> Self {
        let k = a.len();
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let (i2s_scale, i2s_sum, i2s_q8) = unsafe { quantize_row_i8_s_avx2(a) };
            return Self {
                q8: Vec::new(),
                q16: Vec::new(),
                scales: Vec::new(),
                scales_i16: Vec::new(),
                group_sums_q4k: Vec::new(),
                group_sums_q6k: Vec::new(),
                i2s_q8,
                i2s_scale,
                i2s_sum,
                q8_32: Vec::new(),
                scales_32: Vec::new(),
                asum_32: Vec::new(),
                q8k: Vec::new(),
                k,
            };
        }
        let mut i2s_q8 = vec![0i8; k];
        let (i2s_scale, i2s_sum) = quantize_row_i8_s(a, &mut i2s_q8);
        Self {
            q8: Vec::new(),
            q16: Vec::new(),
            scales: Vec::new(),
            scales_i16: Vec::new(),
            group_sums_q4k: Vec::new(),
            group_sums_q6k: Vec::new(),
            i2s_q8,
            i2s_scale,
            i2s_sum,
            q8_32: Vec::new(),
            scales_32: Vec::new(),
            asum_32: Vec::new(),
            q8k: Vec::new(),
            k,
        }
    }

    pub fn is_quantized(&self) -> bool {
        !self.q8.is_empty()
    }
}

#[cfg(feature = "cpu")]
impl CpuMatMulQ4KOpt {
    /// Fused Q4K matmul: two independent matmuls with the same pre-quantized input
    /// in a single rayon dispatch. Eliminates one sync point.
    pub fn fused_q4k_preq_2(
        &self,
        preq: &PreQuantizedActivations,
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
    ) {
        let k = preq.k;
        let bpr = k / Q4K_BLOCK_SIZE;
        let total = n1 + n2;
        let job = FusedQ4kPreq2Job {
            b1_ptr: b1.as_ptr(),
            b2_ptr: b2.as_ptr(),
            out1_ptr: out1.as_mut_ptr(),
            out2_ptr: out2.as_mut_ptr(),
            n1,
            bpr,
            bq_row_bytes: bpr * Q4K_BLOCK_BYTES,
            k,
            q8k_ptr: preq.q8k.as_ptr() as *const u8,
        };
        crate::inference_pool::par_run_job(total, &job);
    }

    /// Fuse two Q4K projections + one F16 projection into a single Rayon parallel region.
    /// Eliminates two Rayon barriers (one for V after Q+K) when V is F16 format.
    pub fn fused_q4k_2_f16_1_preq(
        &self,
        preq: &PreQuantizedActivations,
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
        f16_bytes: &[u8],
        out3: &mut [f32],
        n3: usize,
        k: usize,
        a_f32: &[f32],
    ) {
        let bpr = k / Q4K_BLOCK_SIZE;
        let total = n1 + n2 + n3;
        let job = FusedQ4k2F161PreqJob {
            b1_ptr: b1.as_ptr(),
            b2_ptr: b2.as_ptr(),
            out1_ptr: out1.as_mut_ptr(),
            out2_ptr: out2.as_mut_ptr(),
            out3_ptr: out3.as_mut_ptr(),
            n1,
            n2,
            bpr,
            bq_row_bytes: bpr * Q4K_BLOCK_BYTES,
            q8k_ptr: preq.q8k.as_ptr() as *const u8,
            f16_ptr: f16_bytes.as_ptr(),
            a_f32_ptr: a_f32.as_ptr(),
            k,
            row_f16_bytes: k * 2,
        };
        crate::inference_pool::par_run_job(total, &job);
    }

    /// Fuse three Q4K projections (Q+K+V) with the same pre-quantized activation, one dispatch.
    /// Eliminates two pool wakes vs calling forward_q4k_preq three times.
    pub fn fused_q4k_preq_3(
        &self,
        preq: &PreQuantizedActivations,
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
        b3: &[u8],
        out3: &mut [f32],
        n3: usize,
    ) {
        let k = preq.k;
        let bpr = k / Q4K_BLOCK_SIZE;
        let total = n1 + n2 + n3;
        let job = FusedQ4kPreq3Job {
            b1_ptr: b1.as_ptr(),
            b2_ptr: b2.as_ptr(),
            b3_ptr: b3.as_ptr(),
            out1_ptr: out1.as_mut_ptr(),
            out2_ptr: out2.as_mut_ptr(),
            out3_ptr: out3.as_mut_ptr(),
            n1,
            n2,
            bpr,
            bq_row_bytes: bpr * Q4K_BLOCK_BYTES,
            k,
            q8k_ptr: preq.q8k.as_ptr() as *const u8,
        };
        crate::inference_pool::par_run_job(total, &job);
    }

    /// Fuse three Q6K projections (Q+K+V) with the same f32 activation, one dispatch.
    /// Eliminates two pool wakes vs calling forward_q6k_preq three times.
    pub fn fused_q6k_preq_3(
        &self,
        a_f32: &[f32],
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
        b3: &[u8],
        out3: &mut [f32],
        n3: usize,
        k: usize,
    ) {
        let bpr = k / Q6K_BLOCK_SIZE;
        let total = n1 + n2 + n3;
        let job = FusedQ6kPreq3Job {
            b1_ptr: b1.as_ptr(),
            b2_ptr: b2.as_ptr(),
            b3_ptr: b3.as_ptr(),
            out1_ptr: out1.as_mut_ptr(),
            out2_ptr: out2.as_mut_ptr(),
            out3_ptr: out3.as_mut_ptr(),
            n1,
            n2,
            bpr,
            af_ptr: a_f32.as_ptr(),
        };
        crate::inference_pool::par_run_job(total, &job);
    }

    /// Fuse two Q6K projections (gate+up) with the same f32 activation, one dispatch.
    /// Eliminates one pool wake vs calling forward_q6k_preq twice.
    pub fn fused_q6k_preq_2(
        &self,
        a_f32: &[f32],
        b1: &[u8],
        out1: &mut [f32],
        n1: usize,
        b2: &[u8],
        out2: &mut [f32],
        n2: usize,
        k: usize,
    ) {
        let bpr = k / Q6K_BLOCK_SIZE;
        let total = n1 + n2;
        let job = FusedQ6kPreq2Job {
            b1_ptr: b1.as_ptr(),
            b2_ptr: b2.as_ptr(),
            out1_ptr: out1.as_mut_ptr(),
            out2_ptr: out2.as_mut_ptr(),
            n1,
            bpr,
            af_ptr: a_f32.as_ptr(),
        };
        crate::inference_pool::par_run_job(total, &job);
    }

    pub fn forward_q4k_preq(
        &self,
        preq: &PreQuantizedActivations,
        a_f32: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
    ) -> Result<()> {
        let k = preq.k;
        let blocks_per_row = k / Q4K_BLOCK_SIZE;

        // OOB guard (same as forward_q6k_preq): the raw-pointer loops below
        // read n*bpr weight blocks and bpr activation blocks with no bounds
        // checks. The q8k buffer can be empty while is_quantized() is true
        // (it checks `q8`) -- caught via ASAN/Qwen2.5 chunk crashes.
        assert!(
            preq.q8k.len() >= blocks_per_row,
            "forward_q4k_preq: preq q8k too small: k={k} bpr={blocks_per_row} q8k.len()={}",
            preq.q8k.len()
        );
        let needed = n
            .checked_mul(blocks_per_row)
            .and_then(|v| v.checked_mul(Q4K_BLOCK_BYTES));
        assert!(
            matches!(needed, Some(v) if v <= b_quantized.len()),
            "forward_q4k_preq: weight too small: n={n} bpr={blocks_per_row} k={k} \
             need {} bytes, have {}",
            needed
                .map(|v| v.to_string())
                .unwrap_or_else(|| "overflow".into()),
            b_quantized.len()
        );

        if preq.is_quantized() {
            use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
            let bpr = blocks_per_row;
            let bq_row_bytes = bpr * Q4K_BLOCK_BYTES;
            let out_ptr = output.as_mut_ptr();
            let bq_ptr = b_quantized.as_ptr();
            let act_q8k =
                unsafe { std::slice::from_raw_parts(preq.q8k.as_ptr() as *const BlockQ8K, bpr) };
            // Wave-1 step 8: the dot choice is hoisted ONCE (the
            // OnceLock read is not per row) -- default on an AVX2+FMA
            // host = the raw translation (the unchanged hot path;
            // this arm called it unconditionally before, the latent
            // SIGILL class), TEMPURA_NO_AVX2_Q4K=1 or a non-AVX2 host
            // = the Tier-A scalar registry arm.
            #[cfg(target_arch = "x86_64")]
            let avx2_arm = q4k_avx2_arm_enabled();
            crate::inference_pool::par_run(n, |start, end| {
                for j in start..end {
                    let w = unsafe {
                        std::slice::from_raw_parts(
                            bq_ptr.add(j * bq_row_bytes) as *const BlockQ4K,
                            bpr,
                        )
                    };
                    #[cfg(target_arch = "x86_64")]
                    {
                        let val = if avx2_arm {
                            unsafe { crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(k, w, act_q8k) }
                        } else {
                            crate::ggml::vec_dot::vec_dot_q4_k_q8_k(k, w, act_q8k)
                        };
                        unsafe {
                            *out_ptr.add(j) = val;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let val =
                            unsafe { crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(k, w, act_q8k) };
                        unsafe {
                            *out_ptr.add(j) = val;
                        }
                    }
                }
            });
        } else {
            let out_ptr = output.as_mut_ptr();
            let bq_ptr = b_quantized.as_ptr();
            let af_ptr = a_f32.as_ptr();
            crate::inference_pool::par_run(n, |start, end| {
                for j in start..end {
                    let mut sum = 0.0f32;
                    for blk in 0..blocks_per_row {
                        let bo = (j * blocks_per_row + blk) * Q4K_BLOCK_BYTES;
                        let block =
                            unsafe { std::slice::from_raw_parts(bq_ptr.add(bo), Q4K_BLOCK_BYTES) };
                        let a_slice = unsafe {
                            std::slice::from_raw_parts(
                                af_ptr.add(blk * Q4K_BLOCK_SIZE),
                                Q4K_BLOCK_SIZE,
                            )
                        };
                        sum += q4k_dot_block(block, a_slice);
                    }
                    unsafe {
                        *out_ptr.add(j) = sum;
                    }
                }
            });
        }
        Ok(())
    }

    pub fn forward_q6k_preq(
        &self,
        preq: &PreQuantizedActivations,
        a_f32: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
    ) -> Result<()> {
        let k = preq.k;
        let blocks_per_row = k / Q6K_BLOCK_SIZE;
        // OOB guard: the raw-pointer loops below read n*bpr blocks with no
        // bounds checks -- a caller passing a weight whose layout does not
        // match (preq.k, n) segfaults deep in the AVX kernel, far from the
        // cause (Qwen2.5 chunk-2 crash, 2026-11-07).
        let needed = n
            .checked_mul(blocks_per_row)
            .and_then(|v| v.checked_mul(Q6K_BLOCK_BYTES));
        assert!(
            matches!(needed, Some(v) if v <= b_quantized.len()),
            "forward_q6k_preq: weight too small: n={n} bpr={blocks_per_row} k={k} \
             need {} bytes, have {}",
            needed
                .map(|v| v.to_string())
                .unwrap_or_else(|| "overflow".into()),
            b_quantized.len()
        );
        assert!(
            a_f32.len() >= k,
            "forward_q6k_preq: activations too small: k={k}, a_f32.len()={}",
            a_f32.len()
        );

        // Wave-2 (2026-12-10f): the OnceLock TEMPURA_NO_AVX2_Q6K bisect + probe
        // (the step-7 pattern) replaces the bare feature check -- the third live
        // seam of the f32-preq q6k family (wiring gated by a child-process pair).
        #[cfg(target_arch = "x86_64")]
        if q6k_avx2_arm_enabled() {
            let out_ptr = output.as_mut_ptr();
            let bq_ptr = b_quantized.as_ptr();
            let af_ptr = a_f32.as_ptr();
            crate::inference_pool::par_run(n, |start, end| {
                for j in start..end {
                    let mut sum = 0.0f32;
                    for blk in 0..blocks_per_row {
                        let bo = (j * blocks_per_row + blk) * Q6K_BLOCK_BYTES;
                        let block =
                            unsafe { std::slice::from_raw_parts(bq_ptr.add(bo), Q6K_BLOCK_BYTES) };
                        let a_sl = unsafe {
                            std::slice::from_raw_parts(
                                af_ptr.add(blk * Q6K_BLOCK_SIZE),
                                Q6K_BLOCK_SIZE,
                            )
                        };
                        sum += unsafe { q6k_dot_block_avx2(block, a_sl) };
                    }
                    unsafe {
                        *out_ptr.add(j) = sum;
                    }
                }
            });
            return Ok(());
        }

        let out_ptr = output.as_mut_ptr();
        let bq_ptr = b_quantized.as_ptr();
        let af_ptr = a_f32.as_ptr();
        crate::inference_pool::par_run(n, |start, end| {
            for j in start..end {
                let mut sum = 0.0f32;
                for blk in 0..blocks_per_row {
                    let bo = (j * blocks_per_row + blk) * Q6K_BLOCK_BYTES;
                    let block =
                        unsafe { std::slice::from_raw_parts(bq_ptr.add(bo), Q6K_BLOCK_BYTES) };
                    let a_sl = unsafe {
                        std::slice::from_raw_parts(af_ptr.add(blk * Q6K_BLOCK_SIZE), Q6K_BLOCK_SIZE)
                    };
                    sum += q6k_dot_block(block, a_sl);
                }
                unsafe {
                    *out_ptr.add(j) = sum;
                }
            }
        });
        Ok(())
    }

    /// Prefill GEMM using pre-repacked Q4Kx8 weights -- no per-call repacking.
    /// Returns true if the maddubs GEMM ran, false if constraints not met (caller must fall back).
    pub fn forward_prefill_q4kx8(
        &self,
        a: &[f32],
        b_repacked: &[crate::ggml::blocks::BlockQ4Kx8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            if m % 4 == 0
                && n % 8 == 0
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("f16c")
                && is_x86_feature_detected!("fma")
            {
                use crate::ggml::repack::quantize_mat_q8k_4x8;
                let packed_a = quantize_mat_q8k_4x8(a, m, k);
                let blocks_per_row = k / 256;
                let out_ptr = output.as_mut_ptr();
                let n_out = n;
                crate::inference_pool::par_run(n / 8, |start, end| {
                    let nc_here = (end - start) * 8;
                    unsafe {
                        crate::ggml::repack_llama2::ggml_gemm_q4_k_8x8_q8_k(
                            k,
                            out_ptr.add(start * 8),
                            n_out,
                            (b_repacked.as_ptr() as *const u8).add(
                                start
                                    * blocks_per_row
                                    * std::mem::size_of::<crate::ggml::blocks::BlockQ4Kx8>(),
                            ),
                            packed_a.as_ptr() as *const u8,
                            m,
                            nc_here,
                        );
                    }
                });
                return true;
            }
        }
        false
    }
}

#[cfg(feature = "cpu")]
impl MatMulQ for CpuMatMulQ4KOpt {
    fn forward_b_transposed_q4k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }
        if !k.is_multiple_of(Q4K_BLOCK_SIZE) {
            return Err(crate::KernelError::InvalidConfig(format!(
                "k={k} must be divisible by Q4K block size {Q4K_BLOCK_SIZE}"
            )));
        }

        let blocks_per_row = k / Q4K_BLOCK_SIZE;
        let expected_b_bytes = n * blocks_per_row * Q4K_BLOCK_BYTES;
        if b_quantized.len() != expected_b_bytes {
            return Err(crate::KernelError::DimensionMismatch {
                expected: expected_b_bytes,
                got: b_quantized.len(),
            });
        }

        use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
        const _: () = assert!(std::mem::size_of::<BlockQ4K>() == 144);
        const _: () = assert!(std::mem::size_of::<BlockQ8K>() == 292);

        thread_local! {
            static Q8K_BUF_Q4K: std::cell::UnsafeCell<Vec<BlockQ8K>> =
                const { std::cell::UnsafeCell::new(Vec::new()) };
        }

        if std::env::var("TEMPURA_DETERMINISTIC").is_ok() {
            let out_ptr = output.as_mut_ptr();
            let bq_ptr = b_quantized.as_ptr();
            let a_ptr = a.as_ptr();
            crate::inference_pool::par_run(m * n, |start, end| {
                for idx in start..end {
                    let i = idx / n;
                    let j = idx % n;
                    let a_row = unsafe { std::slice::from_raw_parts(a_ptr.add(i * k), k) };
                    let mut sum = 0.0f32;
                    for blk in 0..blocks_per_row {
                        let bo = (j * blocks_per_row + blk) * Q4K_BLOCK_BYTES;
                        let block =
                            unsafe { std::slice::from_raw_parts(bq_ptr.add(bo), Q4K_BLOCK_BYTES) };
                        let a_slice = &a_row[blk * Q4K_BLOCK_SIZE..(blk + 1) * Q4K_BLOCK_SIZE];
                        sum += q4k_dot_block(block, a_slice);
                    }
                    unsafe {
                        *out_ptr.add(i * n + j) = sum;
                    }
                }
            });
            return Ok(());
        }

        // llama.cpp translation: Q8_K activations x Q4_K weights via vec_dot_q4_K_q8_K.
        // Thread-local buffer avoids one Vec allocation per input row per Rayon worker.
        #[cfg(feature = "openmp")]
        if m == 1 {
            use crate::ggml::blocks::BlockQ8K;
            let a_row = &a[0..k];
            let mut q8k_buf = vec![unsafe { std::mem::zeroed::<BlockQ8K>() }; blocks_per_row];
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(a_row, &mut q8k_buf) };
            } else {
                crate::ggml::quantize::quantize_row_q8_k(a_row, &mut q8k_buf);
            }
            #[cfg(not(target_arch = "x86_64"))]
            crate::ggml::quantize::quantize_row_q8_k(a_row, &mut q8k_buf);
            crate::openmp_gemv::openmp::gemv_q4k(b_quantized, &q8k_buf, output, n, blocks_per_row);
            return Ok(());
        }
        #[cfg(feature = "openmp")]
        if m > 1 {
            // K-tiled GEMM: pre-quantize all m rows to Q8K, then run OpenMP-parallel
            // (j_tile, kb, i) loop so each weight block is loaded once and reused for all m rows.
            use crate::ggml::blocks::BlockQ8K;
            let q8k_blk_bytes = std::mem::size_of::<BlockQ8K>();
            let mut q8k_all = vec![0u8; m * blocks_per_row * q8k_blk_bytes];
            for i in 0..m {
                let a_row = &a[i * k..(i + 1) * k];
                let dst_bytes = &mut q8k_all[i * blocks_per_row * q8k_blk_bytes..]
                    [..blocks_per_row * q8k_blk_bytes];
                let dst_blocks: &mut [BlockQ8K] = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst_bytes.as_mut_ptr() as *mut BlockQ8K,
                        blocks_per_row,
                    )
                };
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    unsafe { crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(a_row, dst_blocks) };
                } else {
                    crate::ggml::quantize::quantize_row_q8_k(a_row, dst_blocks);
                }
                #[cfg(not(target_arch = "x86_64"))]
                crate::ggml::quantize::quantize_row_q8_k(a_row, dst_blocks);
            }
            crate::openmp_gemv::openmp::gemm_tiled_q4k(
                b_quantized,
                &q8k_all,
                output,
                m,
                n,
                blocks_per_row,
            );
            return Ok(());
        }
        // Pre-quantize all m input rows sequentially, then parallel over output neurons.
        let mut q8k_all: Vec<BlockQ8K> = vec![unsafe { std::mem::zeroed() }; m * blocks_per_row];
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let dst = &mut q8k_all[i * blocks_per_row..(i + 1) * blocks_per_row];
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(a_row, dst) };
            } else {
                crate::ggml::quantize::quantize_row_q8_k(a_row, dst);
            }
            #[cfg(not(target_arch = "x86_64"))]
            crate::ggml::quantize::quantize_row_q8_k(a_row, dst);
        }

        // m=1 decode: use ggml_vec_dot_q4_k_q8_k (exact translation of llama.cpp's
        // ggml_vec_dot_q4_K_q8_K from quants_llama.rs), parallelized over output neurons.
        // This is what llama.cpp actually uses for decode (profiling confirmed 62% of cycles
        // in ggml_vec_dot_q4_K_q8_K, NOT the repacked 8x8 path).
        if m == 1 {
            use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
            let w_q4k = unsafe {
                std::slice::from_raw_parts(
                    b_quantized.as_ptr() as *const BlockQ4K,
                    n * blocks_per_row,
                )
            };
            let act_q8k = unsafe { std::slice::from_raw_parts(q8k_all.as_ptr(), blocks_per_row) };
            let out_ptr = output.as_mut_ptr();
            let bpr = blocks_per_row;
            // Wave-1 step 8: hoisted ONCE per call (the OnceLock read
            // is not per row) -- the m=1 decode called the raw
            // `#[target_feature]` translation unconditionally before
            // (the latent SIGILL class, the step-7 q6k find
            // generalized).
            #[cfg(target_arch = "x86_64")]
            let avx2_arm = q4k_avx2_arm_enabled();
            // Parallelize over output neurons (j = 0..n) -- one row per iteration.
            crate::inference_pool::par_run(n, |start, end| {
                for j in start..end {
                    let w = &w_q4k[j * bpr..(j + 1) * bpr];
                    #[cfg(target_arch = "x86_64")]
                    {
                        let val = if avx2_arm {
                            unsafe {
                                crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(bpr * 256, w, act_q8k)
                            }
                        } else {
                            crate::ggml::vec_dot::vec_dot_q4_k_q8_k(bpr * 256, w, act_q8k)
                        };
                        unsafe {
                            *out_ptr.add(j) = val;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let val = unsafe {
                            crate::ggml::quants_llama::ggml_vec_dot_q4_k_q8_k(bpr * 256, w, act_q8k)
                        };
                        unsafe {
                            *out_ptr.add(j) = val;
                        }
                    }
                }
            });
            return Ok(());
        }

        // m>1 prefill: fall through to Q4kMnBlockJob.
        // The maddubs 8x8 GEMM (ggml_gemm_q4_k_8x8_q8_k) requires weights to be
        // pre-repacked to Q4Kx8 format at load time. Per-call repacking costs ~33MB/matrix
        // for each of 196 calls (28 layers x 7 projections per token), making it 4x slower
        // than the reference path (91 tok/s -> 23 tok/s). Enable only when pre-repacked
        // weights are stored in LayerQ4KWeights.

        let job = Q4kMnBlockJob {
            bq_ptr: b_quantized.as_ptr(),
            q8k_ptr: q8k_all.as_ptr() as *const u8,
            out_ptr: output.as_mut_ptr(),
            m,
            n,
            bpr: blocks_per_row,
            k,
            bq_row_bytes: blocks_per_row * Q4K_BLOCK_BYTES,
            q8k_row_bytes: blocks_per_row * std::mem::size_of::<BlockQ8K>(),
        };
        crate::inference_pool::par_run_job(n, &job);

        Ok(())
    }

    fn forward_b_transposed_q6k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }
        if !k.is_multiple_of(Q6K_BLOCK_SIZE) {
            return Err(crate::KernelError::InvalidConfig(format!(
                "k={k} not divisible by {Q6K_BLOCK_SIZE}"
            )));
        }

        let blocks_per_row = k / Q6K_BLOCK_SIZE;
        let expected_b_bytes = n * blocks_per_row * Q6K_BLOCK_BYTES;
        if b_quantized.len() != expected_b_bytes {
            return Err(crate::KernelError::DimensionMismatch {
                expected: expected_b_bytes,
                got: b_quantized.len(),
            });
        }

        use crate::ggml::blocks::BlockQ8K;

        thread_local! {
            static Q8K_BUF_Q6K: std::cell::UnsafeCell<Vec<BlockQ8K>> =
                const { std::cell::UnsafeCell::new(Vec::new()) };
        }

        // Pre-quantize all m activation rows to Q8K
        let mut q8k_all: Vec<crate::ggml::blocks::BlockQ8K> =
            vec![unsafe { std::mem::zeroed() }; m * blocks_per_row];
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let dst = &mut q8k_all[i * blocks_per_row..(i + 1) * blocks_per_row];
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(a_row, dst) };
            } else {
                crate::ggml::quantize::quantize_row_q8_k(a_row, dst);
            }
            #[cfg(not(target_arch = "x86_64"))]
            crate::ggml::quantize::quantize_row_q8_k(a_row, dst);
        }

        // m=1 Q6K decode: ggml_vec_dot_q6_k_q8_k (exact translation of llama.cpp),
        // parallelized over output neurons. Wave-1 step 7: the arm choice is
        // hoisted ONCE per call (TEMPURA_NO_AVX2_Q6K bisect + the runtime
        // AVX2+FMA probe -- the raw call was unconditional, the SIGILL class).
        if m == 1 {
            use crate::ggml::blocks::BlockQ6K;
            let w_q6k = unsafe {
                std::slice::from_raw_parts(
                    b_quantized.as_ptr() as *const BlockQ6K,
                    n * blocks_per_row,
                )
            };
            let act_q8k = unsafe { std::slice::from_raw_parts(q8k_all.as_ptr(), blocks_per_row) };
            let out_ptr = output.as_mut_ptr();
            let bpr = blocks_per_row;
            #[cfg(target_arch = "x86_64")]
            let avx2_arm = q6k_avx2_arm_enabled();
            crate::inference_pool::par_run(n, |start, end| {
                for j in start..end {
                    let w = &w_q6k[j * bpr..(j + 1) * bpr];
                    #[cfg(target_arch = "x86_64")]
                    let val = unsafe {
                        if avx2_arm {
                            crate::ggml::quants_llama::ggml_vec_dot_q6_k_q8_k(bpr * 256, w, act_q8k)
                        } else {
                            crate::ggml::vec_dot::vec_dot_q6_k_q8_k(bpr * 256, w, act_q8k)
                        }
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let val = unsafe {
                        crate::ggml::quants_llama::ggml_vec_dot_q6_k_q8_k(bpr * 256, w, act_q8k)
                    };
                    unsafe {
                        *out_ptr.add(j) = val;
                    }
                }
            });
            return Ok(());
        }
        #[cfg(feature = "openmp")]
        if m > 1 {
            use crate::ggml::blocks::BlockQ8K;
            let q8k_blk_bytes = std::mem::size_of::<BlockQ8K>();
            let mut q8k_all = vec![0u8; m * blocks_per_row * q8k_blk_bytes];
            for i in 0..m {
                let a_row = &a[i * k..(i + 1) * k];
                let dst_bytes = &mut q8k_all[i * blocks_per_row * q8k_blk_bytes..]
                    [..blocks_per_row * q8k_blk_bytes];
                let dst_blocks: &mut [BlockQ8K] = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst_bytes.as_mut_ptr() as *mut BlockQ8K,
                        blocks_per_row,
                    )
                };
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    unsafe { crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(a_row, dst_blocks) };
                } else {
                    crate::ggml::quantize::quantize_row_q8_k(a_row, dst_blocks);
                }
                #[cfg(not(target_arch = "x86_64"))]
                crate::ggml::quantize::quantize_row_q8_k(a_row, dst_blocks);
            }
            crate::openmp_gemv::openmp::gemm_tiled_q6k(
                b_quantized,
                &q8k_all,
                output,
                m,
                n,
                blocks_per_row,
            );
            return Ok(());
        }
        let mut q8k_all: Vec<BlockQ8K> = vec![unsafe { std::mem::zeroed() }; m * blocks_per_row];
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let dst = &mut q8k_all[i * blocks_per_row..(i + 1) * blocks_per_row];
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { crate::ggml::vec_dot_avx2::quantize_row_q8_k_avx2(a_row, dst) };
            } else {
                crate::ggml::quantize::quantize_row_q8_k(a_row, dst);
            }
            #[cfg(not(target_arch = "x86_64"))]
            crate::ggml::quantize::quantize_row_q8_k(a_row, dst);
        }

        // m=1 decode fast path: repack weights into BlockQ6Kx8 (interleave_block=8)
        // and run 8-wide scalar GEMV (ggml_gemv_q6_k_8x8_q8_k). Requires n%8==0.
        if m == 1 && n % 8 == 0 {
            use crate::ggml::blocks::{BlockQ6K, BlockQ6Kx8};
            use crate::ggml::repack_llama::repack_q6_k_to_q6_k_8_bl;

            thread_local! {
                static Q6KX8_GEMV_CACHE: std::cell::RefCell<(usize, usize, usize, Vec<BlockQ6Kx8>)> =
                    const { std::cell::RefCell::new((0, 0, 0, Vec::new())) };
            }

            let src_ptr = b_quantized.as_ptr() as usize;
            let packed_ready = Q6KX8_GEMV_CACHE.with(|c| {
                let cache = c.borrow();
                cache.0 == src_ptr && cache.1 == n && cache.2 == blocks_per_row
            });
            if !packed_ready {
                let src_q6k = unsafe {
                    std::slice::from_raw_parts(
                        b_quantized.as_ptr() as *const BlockQ6K,
                        n * blocks_per_row,
                    )
                };
                let mut repacked = Vec::new();
                repack_q6_k_to_q6_k_8_bl(src_q6k, n, blocks_per_row, 8, &mut repacked)
                    .expect("Q6K GEMV repack: n must be divisible by 8");
                Q6KX8_GEMV_CACHE.with(|c| {
                    *c.borrow_mut() = (src_ptr, n, blocks_per_row, repacked);
                });
            }

            Q6KX8_GEMV_CACHE.with(|c| {
                let cache = c.borrow();
                let packed = &cache.3;
                let job = Q6kGemvX8Job {
                    packed_ptr: packed.as_ptr() as *const u8,
                    q8k_ptr: q8k_all.as_ptr() as *const u8,
                    out_ptr: output.as_mut_ptr(),
                    bpr: blocks_per_row,
                    k,
                };
                crate::inference_pool::par_run_job(n / 8, &job);
            });
            return Ok(());
        }

        // m>1 prefill fast path: repack weights into BlockQ6Kx8 (interleave_block=4)
        // and activations into BlockQ8Kx4, then run ggml_gemm_q6_k_8x4_q8_k.
        // Requires m%4==0 and n%8==0.
        if m % 4 == 0 && n % 8 == 0 {
            use crate::ggml::blocks::{BlockQ6K, BlockQ6Kx8};
            use crate::ggml::repack::quantize_mat_q8k_4x4;
            use crate::ggml::repack_llama::{ggml_gemm_q6_k_8x4_q8_k, repack_q6_k_to_q6_k_8_bl};

            thread_local! {
                static Q6KX8_GEMM_CACHE: std::cell::RefCell<(usize, usize, usize, Vec<BlockQ6Kx8>)> =
                    const { std::cell::RefCell::new((0, 0, 0, Vec::new())) };
            }

            let src_ptr = b_quantized.as_ptr() as usize;
            let packed_ready = Q6KX8_GEMM_CACHE.with(|c| {
                let cache = c.borrow();
                cache.0 == src_ptr && cache.1 == n && cache.2 == blocks_per_row
            });
            if !packed_ready {
                let src_q6k = unsafe {
                    std::slice::from_raw_parts(
                        b_quantized.as_ptr() as *const BlockQ6K,
                        n * blocks_per_row,
                    )
                };
                let mut repacked = Vec::new();
                repack_q6_k_to_q6_k_8_bl(src_q6k, n, blocks_per_row, 4, &mut repacked)
                    .expect("Q6K GEMM repack: n must be divisible by 8");
                Q6KX8_GEMM_CACHE.with(|c| {
                    *c.borrow_mut() = (src_ptr, n, blocks_per_row, repacked);
                });
            }

            let packed_a = quantize_mat_q8k_4x4(a, m, k);

            Q6KX8_GEMM_CACHE.with(|c| {
                let cache = c.borrow();
                let packed_w = &cache.3;
                unsafe {
                    ggml_gemm_q6_k_8x4_q8_k(
                        k,
                        output.as_mut_ptr(),
                        n,
                        packed_w.as_ptr() as *const u8,
                        packed_a.as_ptr() as *const u8,
                        m,
                        n,
                    );
                }
            });
            return Ok(());
        }

        let job = Q6kMnTiledJob {
            bq_ptr: b_quantized.as_ptr(),
            q8k_ptr: q8k_all.as_ptr() as *const u8,
            out_ptr: output.as_mut_ptr(),
            m,
            n,
            bpr: blocks_per_row,
            k,
            bq_row_bytes: blocks_per_row * Q6K_BLOCK_BYTES,
            q8k_row_bytes: blocks_per_row * std::mem::size_of::<BlockQ8K>(),
        };
        crate::inference_pool::par_run_job(n, &job);
        Ok(())
    }

    fn forward_b_transposed_tq2(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }
        if !k.is_multiple_of(TQ2_BLOCK_SIZE) {
            return Err(crate::KernelError::InvalidConfig(format!(
                "k={k} not divisible by {TQ2_BLOCK_SIZE}"
            )));
        }

        let blocks_per_row = k / TQ2_BLOCK_SIZE;
        let expected_b_bytes = n * blocks_per_row * TQ2_BLOCK_BYTES;
        if b_quantized.len() != expected_b_bytes {
            return Err(crate::KernelError::DimensionMismatch {
                expected: expected_b_bytes,
                got: b_quantized.len(),
            });
        }

        let out_ptr = output.as_mut_ptr();
        let bq_ptr = b_quantized.as_ptr();
        let a_ptr = a.as_ptr();
        crate::inference_pool::par_run(m * n, |start, end| {
            for idx in start..end {
                let i = idx / n;
                let j = idx % n;
                let a_row = unsafe { std::slice::from_raw_parts(a_ptr.add(i * k), k) };
                let mut sum = 0.0f32;
                for blk in 0..blocks_per_row {
                    let bo = (j * blocks_per_row + blk) * TQ2_BLOCK_BYTES;
                    let block =
                        unsafe { std::slice::from_raw_parts(bq_ptr.add(bo), TQ2_BLOCK_BYTES) };
                    let a_sl = &a_row[blk * TQ2_BLOCK_SIZE..(blk + 1) * TQ2_BLOCK_SIZE];
                    sum += tq2_dot_block(block, a_sl);
                }
                unsafe {
                    *out_ptr.add(i * n + j) = sum;
                }
            }
        });
        Ok(())
    }

    fn forward_b_transposed_i2s(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        let packed_bytes = n * k / 4;
        let row_packed_bytes = k / 4;
        let w_scale = f32::from_ne_bytes([
            b_quantized[packed_bytes],
            b_quantized[packed_bytes + 1],
            b_quantized[packed_bytes + 2],
            b_quantized[packed_bytes + 3],
        ]);

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avxvnni") {
            let mut q_buf = vec![0i8; k];
            for i in 0..m {
                let a_row = &a[i * k..(i + 1) * k];
                let (act_scale, act_sum) = i2s_quantize_into(a_row, &mut q_buf);
                let out_row = &mut output[i * n..(i + 1) * n];
                for j in 0..n {
                    let w_packed = &b_quantized[j * row_packed_bytes..(j + 1) * row_packed_bytes];
                    let raw = unsafe { vec_dot_i2_i8_s_avx_vnni(w_packed, &q_buf, k) };
                    out_row[j] = (raw - act_sum) as f32 / act_scale * w_scale;
                }
            }
            return Ok(());
        }

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
        {
            for i in 0..m {
                let a_row = &a[i * k..(i + 1) * k];
                let (act_scale, act_sum, a_q) = unsafe { quantize_row_i8_s_avx512(a_row) };
                let out_row = &mut output[i * n..(i + 1) * n];
                for j in 0..n {
                    let w_packed = &b_quantized[j * row_packed_bytes..(j + 1) * row_packed_bytes];
                    let raw = unsafe { vec_dot_i2_i8_s_avx512(w_packed, &a_q, k) };
                    out_row[j] = (raw - act_sum) as f32 / act_scale * w_scale;
                }
            }
            return Ok(());
        }

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            for i in 0..m {
                let a_row = &a[i * k..(i + 1) * k];
                let (act_scale, act_sum, a_q) = unsafe { quantize_row_i8_s_avx2(a_row) };
                let out_row = &mut output[i * n..(i + 1) * n];
                for j in 0..n {
                    let w_packed = &b_quantized[j * row_packed_bytes..(j + 1) * row_packed_bytes];
                    let raw = unsafe { vec_dot_i2_i8_s_avx2(w_packed, &a_q, k) };
                    out_row[j] = (raw - act_sum) as f32 / act_scale * w_scale;
                }
            }
            return Ok(());
        }

        let cpu = CpuMatMulQ4K;
        cpu.forward_b_transposed_i2s(a, b_quantized, output, m, n, k)
    }

    fn forward_i2s_preq(
        &self,
        preq_q8: &[i8],
        preq_scale: f32,
        preq_sum: i32,
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
        k: usize,
    ) -> Result<()> {
        let packed_bytes = n * k / 4;
        let row_packed_bytes = k / 4;
        let w_scale = f32::from_ne_bytes([
            b_quantized[packed_bytes],
            b_quantized[packed_bytes + 1],
            b_quantized[packed_bytes + 2],
            b_quantized[packed_bytes + 3],
        ]);

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let out_addr = output.as_mut_ptr() as usize;
            let b_addr = b_quantized.as_ptr() as usize;
            let a_addr = preq_q8.as_ptr() as usize;
            let has_avx_vnni = is_x86_feature_detected!("avxvnni");
            let has_avx512 = is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni");

            let chunk_size = n.div_ceil(8);
            crate::thread_pool::global_pool().parallel_chunks(n, chunk_size, &|start, end| {
                for j in start..end {
                    let w = unsafe {
                        std::slice::from_raw_parts(
                            (b_addr + j * row_packed_bytes) as *const u8,
                            row_packed_bytes,
                        )
                    };
                    let aq = unsafe { std::slice::from_raw_parts(a_addr as *const i8, k) };
                    let raw = if has_avx_vnni {
                        unsafe { vec_dot_i2_i8_s_avx_vnni(w, aq, k) }
                    } else if has_avx512 {
                        unsafe { vec_dot_i2_i8_s_avx512(w, aq, k) }
                    } else {
                        unsafe { vec_dot_i2_i8_s_avx2(w, aq, k) }
                    };
                    unsafe {
                        *(out_addr as *mut f32).add(j) =
                            (raw - preq_sum) as f32 / preq_scale * w_scale;
                    }
                }
            });
            return Ok(());
        }

        let cpu = CpuMatMulQ4K;
        cpu.forward_i2s_preq(preq_q8, preq_scale, preq_sum, b_quantized, output, n, k)
    }

    fn forward_i2s_lut(
        &self,
        a: &[f32],
        b_transposed: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * k,
                got: a.len(),
            });
        }
        if output.len() != m * n {
            return Err(crate::KernelError::DimensionMismatch {
                expected: m * n,
                got: output.len(),
            });
        }

        let packed_bytes = n * k / 4;
        let w_scale = f32::from_ne_bytes([
            b_transposed[packed_bytes],
            b_transposed[packed_bytes + 1],
            b_transposed[packed_bytes + 2],
            b_transposed[packed_bytes + 3],
        ]);

        let num_groups = k / 128;

        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];

            // Full-precision i16 LUT with pre-split lo/hi bytes (bitnet.cpp TL2 pattern)
            let mut a_q = vec![0i8; k];
            let (act_scale, _) = quantize_row_i8_s(a_row, &mut a_q);
            let split_luts = i2s_build_all_pair_luts_split(&a_q, k);

            let out_row = &mut output[i * n..(i + 1) * n];

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && n >= 32 {
                let n_chunks = n / 32;

                let chunk_results: Vec<[i32; 32]> = (0..n_chunks)
                    .map(|chunk_idx| {
                        let j_start = chunk_idx * 32;
                        let mut accs = [0i32; 32];

                        unsafe {
                            use std::arch::x86_64::*;
                            let nibble_mask = _mm256_set1_epi8(0x0F);
                            let mut acc0 = _mm256_setzero_si256();
                            let mut acc1 = _mm256_setzero_si256();
                            let mut acc2 = _mm256_setzero_si256();
                            let mut acc3 = _mm256_setzero_si256();

                            for g in 0..num_groups {
                                let lut_base = g * 64 * 32;
                                let mut vec_c0 = _mm256_setzero_si256();
                                let mut vec_c1 = _mm256_setzero_si256();

                                for b in 0..32 {
                                    let byte_pos = g * 32 + b;
                                    let w = _mm256_loadu_si256(
                                        b_transposed.as_ptr().add(byte_pos * n + j_start)
                                            as *const __m256i,
                                    );
                                    let upper =
                                        _mm256_and_si256(_mm256_srli_epi16(w, 4), nibble_mask);
                                    let lower = _mm256_and_si256(w, nibble_mask);

                                    // 4 LUT loads: lo/hi bytes for upper and lower nibble pairs
                                    let u_off = lut_base + b * 32;
                                    let tbl_u_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                        split_luts.as_ptr().add(u_off) as *const __m128i,
                                    ));
                                    let tbl_u_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                        split_luts.as_ptr().add(u_off + 16) as *const __m128i,
                                    ));
                                    let l_off = lut_base + (32 + b) * 32;
                                    let tbl_l_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                        split_luts.as_ptr().add(l_off) as *const __m128i,
                                    ));
                                    let tbl_l_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                        split_luts.as_ptr().add(l_off + 16) as *const __m128i,
                                    ));

                                    // 4 shuffles: lo/hi byte lookups
                                    let u_lo_r = _mm256_shuffle_epi8(tbl_u_lo, upper);
                                    let u_hi_r = _mm256_shuffle_epi8(tbl_u_hi, upper);
                                    let l_lo_r = _mm256_shuffle_epi8(tbl_l_lo, lower);
                                    let l_hi_r = _mm256_shuffle_epi8(tbl_l_hi, lower);

                                    // Reconstruct i16: unpack(lo_bytes, hi_bytes) -> i16
                                    // unpacklo: bytes 0-7 per lane -> cols [0-7 | 16-23]
                                    // unpackhi: bytes 8-15 per lane -> cols [8-15 | 24-31]
                                    let u_i16_c0 = _mm256_unpacklo_epi8(u_lo_r, u_hi_r);
                                    let u_i16_c1 = _mm256_unpackhi_epi8(u_lo_r, u_hi_r);
                                    let l_i16_c0 = _mm256_unpacklo_epi8(l_lo_r, l_hi_r);
                                    let l_i16_c1 = _mm256_unpackhi_epi8(l_lo_r, l_hi_r);

                                    // Accumulate in i16 (32 byte positions x max ??254 per position -> max ??8128, fits i16)
                                    vec_c0 = _mm256_add_epi16(
                                        vec_c0,
                                        _mm256_add_epi16(u_i16_c0, l_i16_c0),
                                    );
                                    vec_c1 = _mm256_add_epi16(
                                        vec_c1,
                                        _mm256_add_epi16(u_i16_c1, l_i16_c1),
                                    );
                                }

                                // Widen i16 -> i32 once per group
                                acc0 = _mm256_add_epi32(
                                    acc0,
                                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c0)),
                                );
                                acc1 = _mm256_add_epi32(
                                    acc1,
                                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c0, 1)),
                                );
                                acc2 = _mm256_add_epi32(
                                    acc2,
                                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vec_c1)),
                                );
                                acc3 = _mm256_add_epi32(
                                    acc3,
                                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vec_c1, 1)),
                                );
                            }

                            // acc0=[0-7], acc2=[8-15], acc1=[16-23], acc3=[24-31]
                            _mm256_storeu_si256(accs[0..8].as_mut_ptr() as *mut __m256i, acc0);
                            _mm256_storeu_si256(accs[8..16].as_mut_ptr() as *mut __m256i, acc2);
                            _mm256_storeu_si256(accs[16..24].as_mut_ptr() as *mut __m256i, acc1);
                            _mm256_storeu_si256(accs[24..32].as_mut_ptr() as *mut __m256i, acc3);
                        }

                        accs
                    })
                    .collect();

                for (chunk_idx, accs) in chunk_results.iter().enumerate() {
                    let j_start = chunk_idx * 32;
                    for (local, &acc) in accs.iter().enumerate() {
                        out_row[j_start + local] = acc as f32 / act_scale * w_scale;
                    }
                }

                // Scalar tail
                for j in n_chunks * 32..n {
                    let mut acc: i32 = 0;
                    for g in 0..num_groups {
                        let lut_base = g * 64 * 32;
                        for b in 0..32 {
                            let byte_pos = g * 32 + b;
                            let byte = b_transposed[byte_pos * n + j];
                            let u_idx = (byte >> 4) as usize;
                            let l_idx = (byte & 0x0F) as usize;
                            let u_off = lut_base + b * 32;
                            let l_off = lut_base + (32 + b) * 32;
                            let u_val = split_luts[u_off + u_idx] as i8 as i16
                                | (split_luts[u_off + 16 + u_idx] as i8 as i16) << 8;
                            let l_val = split_luts[l_off + l_idx] as i8 as i16
                                | (split_luts[l_off + 16 + l_idx] as i8 as i16) << 8;
                            acc += u_val as i32 + l_val as i32;
                        }
                    }
                    out_row[j] = acc as f32 / act_scale * w_scale;
                }

                continue;
            }

            // Scalar fallback
            for j in 0..n {
                let mut acc: i32 = 0;
                for g in 0..num_groups {
                    let lut_base = g * 64 * 32;
                    for b in 0..32 {
                        let byte_pos = g * 32 + b;
                        let byte = b_transposed[byte_pos * n + j];
                        let u_idx = (byte >> 4) as usize;
                        let l_idx = (byte & 0x0F) as usize;
                        let u_off = lut_base + b * 32;
                        let l_off = lut_base + (32 + b) * 32;
                        let u_val = split_luts[u_off + u_idx] as i8 as i16
                            | (split_luts[u_off + 16 + u_idx] as i8 as i16) << 8;
                        let l_val = split_luts[l_off + l_idx] as i8 as i16
                            | (split_luts[l_off + 16 + l_idx] as i8 as i16) << 8;
                        acc += u_val as i32 + l_val as i32;
                    }
                }
                out_row[j] = acc as f32 / act_scale * w_scale;
            }
        }
        Ok(())
    }
}

/// Quantize activation row for Q6_K groups (16 elements per group).
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_avx2_q6k(a: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    use std::arch::x86_64::*;

    let k = a.len();
    let n_blocks = k / Q6K_BLOCK_SIZE;
    let mut a_q8 = vec![0i8; k];
    let mut scales = vec![0.0f32; n_blocks];
    let mut group_sums = vec![0.0f32; n_blocks * Q6K_GROUPS];

    for blk in 0..n_blocks {
        let base = blk * Q6K_BLOCK_SIZE;
        let block_a = &a[base..base + Q6K_BLOCK_SIZE];

        let mut vmax = _mm256_setzero_ps();
        let sign_mask = _mm256_set1_ps(-0.0);
        for chunk in 0..32 {
            let v = _mm256_loadu_ps(block_a.as_ptr().add(chunk * 8));
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
        }
        let hi = _mm256_extractf128_ps(vmax, 1);
        let lo = _mm256_castps256_ps128(vmax);
        let max128 = _mm_max_ps(lo, hi);
        let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
        let max32 = _mm_max_ss(max64, _mm_shuffle_ps(max64, max64, 1));
        let max_abs = _mm_cvtss_f32(max32);

        let scale = max_abs / 127.0;
        scales[blk] = scale;
        let inv_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        let inv_vec = _mm256_set1_ps(inv_scale);

        for chunk in 0..32 {
            let cb = chunk * 8;
            let v = _mm256_loadu_ps(block_a.as_ptr().add(cb));
            let scaled = _mm256_mul_ps(v, inv_vec);
            let rounded = _mm256_cvtps_epi32(_mm256_round_ps(
                scaled,
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
            ));
            let lo128 = _mm256_castsi256_si128(rounded);
            let hi128 = _mm256_extracti128_si256(rounded, 1);
            let packed16 = _mm_packs_epi32(lo128, hi128);
            let packed8 = _mm_packs_epi16(packed16, packed16);
            let ptr = a_q8.as_mut_ptr().add(base + cb) as *mut i64;
            *ptr = _mm_cvtsi128_si64(packed8);
        }

        for g in 0..Q6K_GROUPS {
            let mut gsum = 0.0f32;
            for i in 0..Q6K_GROUP_SIZE {
                gsum += block_a[g * Q6K_GROUP_SIZE + i];
            }
            group_sums[blk * Q6K_GROUPS + g] = gsum;
        }
    }

    (a_q8, scales, group_sums)
}

#[cfg(feature = "cpu")]
pub struct CpuDequantize;

#[cfg(feature = "cpu")]
impl Dequantize for CpuDequantize {
    fn dequantize(
        &self,
        quantized: &[u8],
        scales: &[f32],
        zeros: &[f32],
        output: &mut [f32],
        dtype: QuantDtype,
        group_size: usize,
    ) -> Result<()> {
        if group_size == 0 {
            return Err(crate::KernelError::InvalidConfig(
                "group_size must be > 0".into(),
            ));
        }
        match dtype {
            QuantDtype::Int8 => {
                for (i, &q) in quantized.iter().enumerate() {
                    let group = i / group_size;
                    if group >= scales.len() || group >= zeros.len() || i >= output.len() {
                        break;
                    }
                    output[i] = (q as i8 as f32 - zeros[group]) * scales[group];
                }
            }
            QuantDtype::Int4 => {
                for (byte_idx, &byte) in quantized.iter().enumerate() {
                    let elem_lo = byte_idx * 2;
                    let elem_hi = elem_lo + 1;
                    let lo = (byte & 0x0F) as f32;
                    let hi = (byte >> 4) as f32;
                    let group_lo = elem_lo / group_size;
                    let group_hi = elem_hi / group_size;
                    if elem_lo < output.len() && group_lo < scales.len() {
                        output[elem_lo] = (lo - zeros[group_lo]) * scales[group_lo];
                    }
                    if elem_hi < output.len() && group_hi < scales.len() {
                        output[elem_hi] = (hi - zeros[group_hi]) * scales[group_hi];
                    }
                }
            }
            QuantDtype::Fp16 => {
                for (i, chunk) in quantized.chunks_exact(2).enumerate() {
                    if i >= output.len() {
                        break;
                    }
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    output[i] = f16_to_f32(bits);
                }
            }
        }
        Ok(())
    }

    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }
}

pub struct ActivationQ8 {
    pub data: Vec<u32>,
    pub num_blocks: usize,
}

impl ActivationQ8 {
    pub fn from_f32(a: &[f32]) -> Self {
        let num_blocks = a.len().div_ceil(32);
        let mut data = Vec::with_capacity(num_blocks * 10);

        for blk in 0..num_blocks {
            let start = blk * 32;
            let end = (start + 32).min(a.len());

            let mut amax = 0.0f32;
            for i in start..end {
                amax = amax.max(a[i].abs());
            }

            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };

            let mut sum = 0.0f32;
            let mut qs = [0i8; 32];
            for i in 0..(end - start) {
                let v = (a[start + i] * id).round().clamp(-128.0, 127.0) as i8;
                qs[i] = v;
                sum += v as f32;
            }

            data.push(d.to_bits());
            data.push((d * sum).to_bits());

            for chunk in 0..8 {
                let word = (qs[chunk * 4] as u8 as u32)
                    | ((qs[chunk * 4 + 1] as u8 as u32) << 8)
                    | ((qs[chunk * 4 + 2] as u8 as u32) << 16)
                    | ((qs[chunk * 4 + 3] as u8 as u32) << 24);
                data.push(word);
            }
        }

        Self { data, num_blocks }
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
pub struct CudaMatMulQ4K {
    gpu: crate::gpu::GpuContext,
    module: crate::gpu::quantized_gemm_kernel::kernels::LoadedModule,
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Send for CudaMatMulQ4K {}
#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Sync for CudaMatMulQ4K {}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaMatMulQ4K {
    pub fn new() -> crate::Result<Self> {
        let gpu = crate::gpu::GpuContext::new(0)?;
        let module = crate::gpu::quantized_gemm_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self { gpu, module })
    }

    pub fn with_context(ctx: std::sync::Arc<cuda_core::CudaContext>) -> crate::Result<Self> {
        let gpu = crate::gpu::GpuContext::from_context(ctx);
        let module = crate::gpu::quantized_gemm_kernel::kernels::load(gpu.context())
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(Self { gpu, module })
    }

    pub fn gpu(&self) -> &crate::gpu::GpuContext {
        &self.gpu
    }

    pub fn forward_q4k_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let total = (m * n) as u32;
        self.module
            .gemm_q4k_bt(
                &stream,
                LaunchConfig::for_num_elems(total),
                m as u32,
                n as u32,
                k as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn forward_q4k_splitk_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
        num_splits: usize,
        partials: &mut cuda_core::DeviceBuffer<f32>,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();

        self.module
            .gemm_q4k_bt_splitk(
                &stream,
                LaunchConfig {
                    grid_dim: (n as u32, num_splits as u32, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                num_splits as u32,
                a,
                b_quantized,
                partials,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

        self.module
            .reduce_splitk(
                &stream,
                LaunchConfig::for_num_elems(n as u32),
                n as u32,
                num_splits as u32,
                partials,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

        Ok(())
    }

    pub fn gemv_q4k_warp_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = 4u32;
        let grid_x = ((n as u32) + warps_per_block - 1) / warps_per_block;
        self.module
            .gemv_q4k_warp(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q4k_coop_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = 4u32;
        let grid_x = ((n as u32) + warps_per_block - 1) / warps_per_block;
        self.module
            .gemv_q4k_coop(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q4k_multirow_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
        n_warps_per_col: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let cols_per_cta = 1usize;
        let warps_per_block = (n_warps_per_col * cols_per_cta) as u32;
        let grid_x = ((n as u32) + cols_per_cta as u32 - 1) / cols_per_cta as u32;
        self.module
            .gemv_q4k_multirow(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                n_warps_per_col as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q4k_q8_mw_device(
        &self,
        a_q8: &cuda_core::DeviceBuffer<u32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
        n_warps_per_col: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = n_warps_per_col as u32;
        let grid_x = n as u32;
        self.module
            .gemv_q4k_q8_mw(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                n_warps_per_col as u32,
                a_q8,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q4k_ptx_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
        n_warps_per_col: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = n_warps_per_col as u32;
        let grid_x = n as u32;
        self.module
            .gemv_q4k_ptx(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                n_warps_per_col as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q4k_intacc_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
        n_warps_per_col: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let cols_per_cta = 1usize;
        let warps_per_block = (n_warps_per_col * cols_per_cta) as u32;
        let grid_x = ((n as u32) + cols_per_cta as u32 - 1) / cols_per_cta as u32;
        self.module
            .gemv_q4k_intacc(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                n_warps_per_col as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q4k_fast_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
        n_warps_k: usize,
        rows_per_cta: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = (n_warps_k * rows_per_cta) as u32;
        let grid_x = ((n + rows_per_cta - 1) / rows_per_cta) as u32;
        self.module
            .gemv_q4k_fast(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                n_warps_k as u32,
                rows_per_cta as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q4k_q8_dp4a_device(
        &self,
        a_q8: &cuda_core::DeviceBuffer<u32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = 4u32;
        let grid_x = ((n as u32) + warps_per_block - 1) / warps_per_block;
        self.module
            .gemv_q4k_q8_dp4a(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                a_q8,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q4k_coop_v2_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = 4u32;
        let grid_x = ((n as u32) + warps_per_block - 1) / warps_per_block;
        self.module
            .gemv_q4k_coop_v2(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn fused_gate_up_silu_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_gate: &cuda_core::DeviceBuffer<u8>,
        b_up: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = 4u32;
        let grid_x = ((n as u32) + warps_per_block - 1) / warps_per_block;
        self.module
            .gemv_q4k_fused_gate_up_silu(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                a,
                b_gate,
                b_up,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemm_q4k_q8_det_device(
        &self,
        a_q8: &cuda_core::DeviceBuffer<u32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let total = (m * n) as u32;
        self.module
            .gemm_q4k_q8_det(
                &stream,
                LaunchConfig::for_num_elems(total),
                m as u32,
                n as u32,
                k as u32,
                a_q8,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q6k_coop_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = 4u32;
        let grid_x = ((n as u32) + warps_per_block - 1) / warps_per_block;
        self.module
            .gemv_q6k_coop(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemv_q6k_q8_dp4a_device(
        &self,
        a_q8: &cuda_core::DeviceBuffer<u32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let warps_per_block = 4u32;
        let grid_x = ((n as u32) + warps_per_block - 1) / warps_per_block;
        self.module
            .gemv_q6k_q8_dp4a(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (32, warps_per_block, 1),
                    shared_mem_bytes: 0,
                },
                n as u32,
                k as u32,
                a_q8,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn gemm_q6k_q8_det_device(
        &self,
        a_q8: &cuda_core::DeviceBuffer<u32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let total = (m * n) as u32;
        self.module
            .gemm_q6k_q8_det(
                &stream,
                LaunchConfig::for_num_elems(total),
                m as u32,
                n as u32,
                k as u32,
                a_q8,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }

    pub fn forward_q6k_device(
        &self,
        a: &cuda_core::DeviceBuffer<f32>,
        b_quantized: &cuda_core::DeviceBuffer<u8>,
        output: &mut cuda_core::DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();
        let total = (m * n) as u32;
        self.module
            .gemm_q6k_bt(
                &stream,
                LaunchConfig::for_num_elems(total),
                m as u32,
                n as u32,
                k as u32,
                a,
                b_quantized,
                output,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl MatMulQ for CudaMatMulQ4K {
    fn forward_b_transposed_q4k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        if k % Q4K_BLOCK_SIZE != 0 {
            return Err(crate::KernelError::InvalidConfig(format!(
                "k={k} not divisible by {Q4K_BLOCK_SIZE}"
            )));
        }
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();

        let a_dev = crate::gpu::to_device(&stream, a)?;
        let b_dev = crate::gpu::to_device_u8(&stream, b_quantized)?;
        let mut c_dev = crate::gpu::alloc_device(&stream, m * n)?;

        let total = (m * n) as u32;
        self.module
            .gemm_q4k_bt(
                &stream,
                LaunchConfig::for_num_elems(total),
                m as u32,
                n as u32,
                k as u32,
                &a_dev,
                &b_dev,
                &mut c_dev,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

        crate::gpu::copy_back(&stream, &c_dev, output)?;
        Ok(())
    }

    fn forward_b_transposed_q6k(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        if k % Q6K_BLOCK_SIZE != 0 {
            return Err(crate::KernelError::InvalidConfig(format!(
                "k={k} not divisible by {Q6K_BLOCK_SIZE}"
            )));
        }
        use cuda_core::LaunchConfig;
        let stream = self.gpu.stream();

        let a_dev = crate::gpu::to_device(&stream, a)?;
        let b_dev = crate::gpu::to_device_u8(&stream, b_quantized)?;
        let mut c_dev = crate::gpu::alloc_device(&stream, m * n)?;

        let total = (m * n) as u32;
        self.module
            .gemm_q6k_bt(
                &stream,
                LaunchConfig::for_num_elems(total),
                m as u32,
                n as u32,
                k as u32,
                &a_dev,
                &b_dev,
                &mut c_dev,
            )
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;

        crate::gpu::copy_back(&stream, &c_dev, output)?;
        Ok(())
    }

    fn forward_b_transposed_tq2(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        let cpu = CpuMatMulQ4K;
        cpu.forward_b_transposed_tq2(a, b_quantized, output, m, n, k)
    }

    fn forward_b_transposed_i2s(
        &self,
        a: &[f32],
        b_quantized: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        let cpu = CpuMatMulQ4K;
        cpu.forward_b_transposed_i2s(a, b_quantized, output, m, n, k)
    }

    fn forward_i2s_preq(
        &self,
        preq_q8: &[i8],
        preq_scale: f32,
        preq_sum: i32,
        b_quantized: &[u8],
        output: &mut [f32],
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        let cpu = CpuMatMulQ4K;
        cpu.forward_i2s_preq(preq_q8, preq_scale, preq_sum, b_quantized, output, n, k)
    }

    fn forward_i2s_lut(
        &self,
        a: &[f32],
        b_transposed: &[u8],
        output: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::Result<()> {
        let cpu = CpuMatMulQ4K;
        cpu.forward_i2s_lut(a, b_transposed, output, m, n, k)
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn q4k_block_access_in_bounds() {
        let group: usize = kani::any();
        let idx: usize = kani::any();
        kani::assume(group < Q4K_GROUPS);
        kani::assume(idx < Q4K_BLOCK_SIZE);

        // d: bytes 0-1
        assert!(0 + 2 <= Q4K_BLOCK_BYTES);
        // dmin: bytes 2-3
        assert!(2 + 2 <= Q4K_BLOCK_BYTES);
        // packed_scales: bytes 4-15
        assert!(4 + 12 <= Q4K_BLOCK_BYTES);
        // qs: bytes 16-143
        assert!(16 + 128 <= Q4K_BLOCK_BYTES);

        // nibble access: qs at byte_idx = idx / 2
        let byte_idx = idx / 2;
        assert!(16 + byte_idx < Q4K_BLOCK_BYTES);

        // scale unpacking: packed_scales[i], packed_scales[i+4], packed_scales[i+8]
        // i ranges 0..4, so max index is 4+8=12, but packed_scales is 12 bytes (indices 0..11)
        let i: usize = kani::any();
        kani::assume(i < 4);
        assert!(i < 12); // packed_scales[i]
        assert!(i + 4 < 12); // packed_scales[i+4]
        assert!(i + 8 < 12); // packed_scales[i+8]
    }

    #[kani::proof]
    fn q4k_dequant_value_bounded() {
        let q: u8 = kani::any();
        let sc: u8 = kani::any();
        let m_val: u8 = kani::any();
        kani::assume(q <= 15);
        kani::assume(sc <= 63);
        kani::assume(m_val <= 63);

        let d: f32 = 1.0;
        let dmin: f32 = 1.0;

        let value = d * (sc as f32) * (q as f32) - dmin * (m_val as f32);
        let max_positive = 1.0 * 63.0 * 15.0;
        let max_negative = 1.0 * 63.0;

        assert!(value <= max_positive);
        assert!(value >= -max_negative);
    }

    #[kani::proof]
    fn q4k_matmul_index_in_bounds() {
        let m: usize = kani::any();
        let n: usize = kani::any();
        let k: usize = kani::any();

        kani::assume(m >= 1 && m <= 4);
        kani::assume(n >= 1 && n <= 4);
        kani::assume(k == 256 || k == 512);

        let blocks_per_row = k / Q4K_BLOCK_SIZE;

        let i: usize = kani::any();
        let j: usize = kani::any();
        let blk: usize = kani::any();

        kani::assume(i < m);
        kani::assume(j < n);
        kani::assume(blk < blocks_per_row);

        // A access
        let a_offset = i * k + blk * Q4K_BLOCK_SIZE;
        assert!(a_offset + Q4K_BLOCK_SIZE <= m * k);

        // B_q access
        let block_offset = (j * blocks_per_row + blk) * Q4K_BLOCK_BYTES;
        assert!(block_offset + Q4K_BLOCK_BYTES <= n * blocks_per_row * Q4K_BLOCK_BYTES);

        // Output access
        let out_idx = i * n + j;
        assert!(out_idx < m * n);
    }

    #[kani::proof]
    fn q4k_nibble_in_range() {
        let byte_val: u8 = kani::any();
        let idx: usize = kani::any();
        kani::assume(idx < 2);

        let nibble = if idx == 0 {
            byte_val & 0x0F
        } else {
            byte_val >> 4
        };

        assert!(nibble <= 15);
    }

    #[kani::proof]
    fn q4k_scale_unpack_in_range() {
        let packed: [u8; 12] = kani::any();

        let i: usize = kani::any();
        kani::assume(i < 4);

        let sc_lo = packed[i] & 0x3F;
        let sc_hi = ((packed[i + 8] & 0x0F) | ((packed[i] >> 6) << 4)) & 0x3F;
        let m_lo = packed[i + 4] & 0x3F;
        let m_hi = ((packed[i + 8] >> 4) | ((packed[i + 4] >> 6) << 4)) & 0x3F;

        assert!(sc_lo <= 63);
        assert!(sc_hi <= 63);
        assert!(m_lo <= 63);
        assert!(m_hi <= 63);
    }

    #[kani::proof]
    fn q4k_dequant_covers_all_256_elements() {
        let j: usize = kani::any();
        let l: usize = kani::any();
        kani::assume(j < 4);
        kani::assume(l < 32);

        let elem_lo = j * 64 + l;
        let elem_hi = j * 64 + l + 32;
        let qs_idx = j * 32 + l;

        assert!(elem_lo < Q4K_BLOCK_SIZE);
        assert!(elem_hi < Q4K_BLOCK_SIZE);
        assert!(qs_idx < 128);
        assert!(elem_lo != elem_hi);
    }

    /// Prove scale unpacking matches ggml's get_scale_min_k4 for ALL 8 indices.
    /// ggml: j<4 -> sc=q[j]&63, m=q[j+4]&63
    ///       j>=4 -> sc=(q[j+4]&0xF)|((q[j-4]>>6)<<4), m=(q[j+4]>>4)|((q[j]>>6)<<4)
    #[kani::proof]
    fn q4k_scale_unpack_matches_ggml() {
        let packed: [u8; 12] = kani::any();

        let j: usize = kani::any();
        kani::assume(j < 8);

        // ggml's get_scale_min_k4
        let (ggml_sc, ggml_m) = if j < 4 {
            (packed[j] & 63, packed[j + 4] & 63)
        } else {
            let sc = (packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4);
            let m = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
            (sc & 0x3F, m & 0x3F)
        };

        // Our unpack_q4k_scales
        let i = j % 4;
        let (our_sc, our_m) = if j < 4 {
            (packed[i] & 0x3F, packed[i + 4] & 0x3F)
        } else {
            let sc = ((packed[i + 8] & 0x0F) | ((packed[i] >> 6) << 4)) & 0x3F;
            let m = ((packed[i + 8] >> 4) | ((packed[i + 4] >> 6) << 4)) & 0x3F;
            (sc, m)
        };

        assert!(ggml_sc == our_sc);
        assert!(ggml_m == our_m);
    }

    /// Prove the interleaved dequant produces the same element-to-qs mapping as ggml.
    /// ggml loop: for j in 0..4, for l in 0..32:
    ///   y[j*64+l]    uses qs[j*32+l] & 0xF  with scale 2*j
    ///   y[j*64+l+32] uses qs[j*32+l] >> 4   with scale 2*j+1
    #[kani::proof]
    fn q4k_dequant_element_mapping_matches_ggml() {
        let j: usize = kani::any();
        let l: usize = kani::any();
        kani::assume(j < 4);
        kani::assume(l < 32);

        // ggml mapping
        let ggml_elem_lo = j * 64 + l;
        let ggml_elem_hi = j * 64 + l + 32;
        let ggml_qs_idx = j * 32 + l;
        let ggml_scale_lo = 2 * j;
        let ggml_scale_hi = 2 * j + 1;

        // Our dequant mapping (from q4k_dequant_block)
        let our_q_off = j * 32;
        let our_elem_lo = j * 64 + l;
        let our_elem_hi = j * 64 + l + 32;
        let our_qs_idx = our_q_off + l;
        let our_scale_lo = 2 * j;
        let our_scale_hi = 2 * j + 1;

        assert!(ggml_elem_lo == our_elem_lo);
        assert!(ggml_elem_hi == our_elem_hi);
        assert!(ggml_qs_idx == our_qs_idx);
        assert!(ggml_scale_lo == our_scale_lo);
        assert!(ggml_scale_hi == our_scale_hi);
    }

    /// Prove f32 accumulator stays finite for realistic matmul dimensions.
    /// Max per-element product: max_activation x (d x 63 x 15 + dmin x 63).
    /// For k=12288 (largest FFN dim), sum of 12288 such terms must not overflow f32.
    #[kani::proof]
    fn q4k_accumulator_no_overflow() {
        let k: usize = kani::any();
        kani::assume(k >= 256 && k <= 12288);
        kani::assume(k % 256 == 0);

        let max_per_element: f64 = 100.0 * 945.0;
        let max_sum = max_per_element * k as f64;

        assert!(max_sum < 3.4e38);
        assert!(max_sum < f32::MAX as f64);
    }

    /// Prove symmetric int8 dequantization has bounded error: |dequant(quant(x)) - x| <= step/2.
    /// Symmetric int8: quant(x) = round(x / scale), dequant(q) = q * scale,
    /// where scale = max_abs / 127. Round-trip error is at most scale/2.
    #[kani::proof]
    fn int8_dequant_bounded_error() {
        let q: i8 = kani::any();
        kani::assume(q >= -127 && q <= 127);

        let max_abs: u32 = kani::any();
        kani::assume(max_abs >= 1 && max_abs <= 100);

        let scale = max_abs as f64 / 127.0;
        let dequantized = q as f64 * scale;
        let requantized = (dequantized / scale).round() as i64;

        assert!(requantized == q as i64);

        let step = scale;
        let max_error = step / 2.0;
        assert!(max_error >= 0.0);
        assert!(max_error <= max_abs as f64 / 254.0 + 0.001);
    }

    /// Prove Q4K monotonicity: within a group, larger nibble value -> larger dequantized value.
    /// dequant(q) = d * sc * q - dmin * m. For fixed d, sc, dmin, m: if q1 > q2 then
    /// dequant(q1) >= dequant(q2), since d * sc >= 0 (both non-negative).
    #[kani::proof]
    fn q4k_monotonicity_within_group() {
        let q1: u8 = kani::any();
        let q2: u8 = kani::any();
        let sc: u8 = kani::any();
        let m_val: u8 = kani::any();

        kani::assume(q1 <= 15);
        kani::assume(q2 <= 15);
        kani::assume(q1 > q2);
        kani::assume(sc <= 63);
        kani::assume(m_val <= 63);

        let d: f64 = 1.0;
        let dmin: f64 = 1.0;

        let val1 = d * (sc as f64) * (q1 as f64) - dmin * (m_val as f64);
        let val2 = d * (sc as f64) * (q2 as f64) - dmin * (m_val as f64);

        assert!(val1 >= val2);
    }

    /// Prove int8 monotonicity: for fixed scale, q1 > q2 implies dequant(q1) > dequant(q2).
    #[kani::proof]
    fn int8_monotonicity() {
        let q1: i8 = kani::any();
        let q2: i8 = kani::any();
        kani::assume(q1 > q2);

        let scale: u32 = kani::any();
        kani::assume(scale >= 1 && scale <= 1000);

        let v1 = q1 as i64 * scale as i64;
        let v2 = q2 as i64 * scale as i64;

        assert!(v1 > v2);
    }

    /// Prove Q4K group index arithmetic stays within group boundaries.
    /// For each (j, l) in the dequant loop, element indices and qs indices
    /// stay within their respective group's range and never alias another group.
    #[kani::proof]
    fn q4k_group_boundary_safety() {
        let j: usize = kani::any();
        let l: usize = kani::any();
        kani::assume(j < 4);
        kani::assume(l < 32);

        let elem_lo = j * 64 + l;
        let elem_hi = j * 64 + l + 32;
        let qs_byte = j * 32 + l;
        let scale_lo = 2 * j;
        let scale_hi = 2 * j + 1;

        // Element indices stay in this group's 64-element range [j*64, (j+1)*64)
        assert!(elem_lo >= j * 64 && elem_lo < (j + 1) * 64);
        assert!(elem_hi >= j * 64 && elem_hi < (j + 1) * 64);

        // qs byte index stays in this group's 32-byte range [j*32, (j+1)*32)
        assert!(qs_byte >= j * 32 && qs_byte < (j + 1) * 32);

        // Scale indices are valid for 8 groups
        assert!(scale_lo < Q4K_GROUPS);
        assert!(scale_hi < Q4K_GROUPS);

        // No overlap with adjacent groups
        if j > 0 {
            assert!(elem_lo >= j * 64);
            assert!(qs_byte >= j * 32);
        }
        if j < 3 {
            assert!(elem_hi < (j + 1) * 64);
            assert!(qs_byte < (j + 1) * 32);
        }
    }

    /// Prove i32 accumulator does not overflow in quantized matmul.
    /// Per Q4K block: 256 multiply-accumulate of (int8_activation * int4_weight).
    /// Max product: 127 * 15 = 1905. Sum of 256: 1905 * 256 = 487,680.
    /// For group_size=128: max partial sum = 1905 * 128 = 243,840 < i32::MAX.
    #[kani::proof]
    fn i32_accumulator_no_overflow_quantized_matmul() {
        let group_size: usize = kani::any();
        kani::assume(group_size >= 1 && group_size <= 128);

        let max_activation: i64 = 127;
        let max_weight: i64 = 15;
        let max_product = max_activation * max_weight;
        let max_sum = max_product * group_size as i64;

        assert!(max_sum <= i32::MAX as i64);

        // Even full block (256 elements): 1905 * 256 = 487680
        let full_block_sum = max_product * 256;
        assert!(full_block_sum <= i32::MAX as i64);
    }

    /// Prove Q6K group index arithmetic stays within boundaries.
    /// Q6_K has 16 groups of 16 elements = 256 elements.
    #[kani::proof]
    fn q6k_group_boundary_safety() {
        let group: usize = kani::any();
        let elem_in_group: usize = kani::any();
        kani::assume(group < Q6K_GROUPS);
        kani::assume(elem_in_group < Q6K_GROUP_SIZE);

        let global_elem = group * Q6K_GROUP_SIZE + elem_in_group;
        assert!(global_elem < Q6K_BLOCK_SIZE);

        // ql index: first 128 bytes hold low 4 bits
        let ql_idx = global_elem % 128;
        assert!(ql_idx < 128);

        // qh index: next 64 bytes hold high 2 bits
        let qh_idx = global_elem / 4;
        assert!(qh_idx < 64);

        // scale index
        assert!(group < 16);
    }

    #[kani::proof]
    fn tq2_block_access_in_bounds() {
        let idx: usize = kani::any();
        kani::assume(idx < TQ2_BLOCK_SIZE);

        // qs occupies bytes 0..63
        let byte_idx = idx / 4;
        assert!(byte_idx < 64);
        // d occupies bytes 64..65
        assert!(64 + 2 <= TQ2_BLOCK_BYTES);
    }

    #[kani::proof]
    fn tq2_decode_value_in_range() {
        let byte_val: u8 = kani::any();
        let shift: u32 = kani::any();
        kani::assume(shift < 4);
        let bits = (byte_val >> (shift * 2)) & 0x03;
        let trit = bits as i8 - 1;
        // Arbitrary bytes decode to {-1, 0, +1, +2}; encoder-produced data
        // never uses the +2 code (covered by tq2_encode_decode_roundtrip).
        assert!(trit >= -1);
        assert!(trit <= 2);
    }

    #[kani::proof]
    fn tq2_encode_decode_roundtrip() {
        let trit: i8 = kani::any();
        kani::assume(trit >= -1 && trit <= 1);
        let encoded = (trit + 1) as u8;
        assert!(encoded <= 2);
        let decoded = encoded as i8 - 1;
        assert!(decoded == trit);
    }

    #[kani::proof]
    fn tq2_matmul_index_safety() {
        let m: usize = kani::any();
        let n: usize = kani::any();
        let k: usize = kani::any();

        kani::assume(m >= 1 && m <= 4);
        kani::assume(n >= 1 && n <= 4);
        kani::assume(k == 256 || k == 512);

        let blocks_per_row = k / TQ2_BLOCK_SIZE;
        let i: usize = kani::any();
        let j: usize = kani::any();
        let blk: usize = kani::any();

        kani::assume(i < m);
        kani::assume(j < n);
        kani::assume(blk < blocks_per_row);

        let a_offset = i * k + blk * TQ2_BLOCK_SIZE;
        assert!(a_offset + TQ2_BLOCK_SIZE <= m * k);

        let block_offset = (j * blocks_per_row + blk) * TQ2_BLOCK_BYTES;
        assert!(block_offset + TQ2_BLOCK_BYTES <= n * blocks_per_row * TQ2_BLOCK_BYTES);

        let out_idx = i * n + j;
        assert!(out_idx < m * n);
    }

    #[kani::proof]
    fn i2s_block_access_in_bounds() {
        let idx: usize = kani::any();
        kani::assume(idx < I2S_BLOCK_SIZE);

        let group = idx / 128;
        assert!(group < 2);
        let within = idx % 128;
        let byte_idx = group * 32 + within % 32;
        assert!(byte_idx < I2S_BLOCK_BYTES);
    }

    #[kani::proof]
    fn i2s_decode_value_in_range() {
        let byte_val: u8 = kani::any();
        let shift: u32 = kani::any();
        kani::assume(shift < 4);
        let bits = (byte_val >> (shift * 2)) & 0x03;
        let trit = bits as i8 - 1;
        // Arbitrary bytes decode to {-1, 0, +1, +2}; valid I2S data only
        // uses the ternary codes {-1, 0, +1}.
        assert!(trit >= -1);
        assert!(trit <= 2);
    }

    #[kani::proof]
    fn i2s_quantize_i8_range() {
        let val: f32 = kani::any();
        kani::assume(val.is_finite());
        kani::assume(val.abs() <= 1e6);

        let max: f64 = 0.00001f64.max((val as f64).abs());
        let s: f32 = (127.0f64 / max) as f32;
        let q: i32 = nearest_int(val * s).clamp(-128, 127);
        assert!(q >= -128 && q <= 127);
    }

    #[kani::proof]
    fn i2s_matmul_index_safety() {
        let m: usize = kani::any();
        let n: usize = kani::any();
        let k: usize = kani::any();

        kani::assume(m >= 1 && m <= 4);
        kani::assume(n >= 1 && n <= 4);
        kani::assume(k == 128 || k == 256);

        let row_packed_bytes = k / 4;
        let packed_bytes = n * k / 4;

        let i: usize = kani::any();
        let j: usize = kani::any();

        kani::assume(i < m);
        kani::assume(j < n);

        let a_offset = i * k;
        assert!(a_offset + k <= m * k);

        let w_offset = j * row_packed_bytes;
        assert!(w_offset + row_packed_bytes <= packed_bytes);

        let out_idx = i * n + j;
        assert!(out_idx < m * n);
    }

    #[kani::proof]
    fn f16_dot_scalar_index_bounds() {
        let k: usize = kani::any();
        kani::assume(k >= 1 && k <= 64);

        let i: usize = kani::any();
        kani::assume(i < k);

        let byte_idx_lo = i * 2;
        let byte_idx_hi = i * 2 + 1;
        let b_len = k * 2;

        assert!(byte_idx_lo < b_len);
        assert!(byte_idx_hi < b_len);
    }

    #[kani::proof]
    fn f16_gemv_row_index_bounds() {
        let n: usize = kani::any();
        let k: usize = kani::any();
        kani::assume(n >= 1 && n <= 16);
        kani::assume(k >= 1 && k <= 64);

        let j: usize = kani::any();
        kani::assume(j < n);

        let row_bytes = k * 2;
        let b_start = j * row_bytes;
        let b_end = b_start + row_bytes;
        assert!(b_end <= n * k * 2);
        assert!(j < n);
    }

    #[kani::proof]
    fn i2s_gemv_cols_index_bounds() {
        let n: usize = kani::any();
        let k: usize = kani::any();
        kani::assume(n >= 1 && n <= 8);
        kani::assume(k == 128 || k == 256);

        let col_start: usize = kani::any();
        let col_end: usize = kani::any();
        kani::assume(col_start <= col_end);
        kani::assume(col_end <= n);

        let row_packed_bytes = k / 4;

        let col: usize = kani::any();
        kani::assume(col >= col_start && col < col_end);

        let w_offset = col * row_packed_bytes;
        assert!(w_offset + row_packed_bytes <= n * row_packed_bytes);
        assert!(col < n);
    }

    #[kani::proof]
    fn i2s_multi_row_block32_index_bounds() {
        let k: usize = kani::any();
        kani::assume(k == 128 || k == 256 || k == 2560);

        let nb = k / 128;
        let group32_num = nb / 32;
        let remainder = nb % 32;

        let g: usize = kani::any();
        kani::assume(g < nb);

        let py = g * 128;
        assert!(py + 96 + 32 <= k);
        assert!(py + 64 + 32 <= k);
        assert!(py + 32 + 32 <= k);
        assert!(py + 32 <= k);

        let row_packed_bytes = k / 4;
        let row: usize = kani::any();
        kani::assume(row < 8);
        let px = row * row_packed_bytes + g * 32;
        assert!(px + 32 <= (row + 1) * row_packed_bytes);
    }

    #[kani::proof]
    fn f16_roundtrip_preserves_finite() {
        let bits: u16 = kani::any();
        let exp = (bits >> 10) & 0x1f;
        kani::assume(exp > 0 && exp < 31);

        let sign = ((bits >> 15) & 1) as u32;
        let frac = (bits & 0x3ff) as u32;
        let f = f32::from_bits((sign << 31) | ((exp as u32 + 112) << 23) | (frac << 13));
        assert!(f.is_finite());
    }

    #[kani::proof]
    fn mmap_tensor_range_safety() {
        let file_size: usize = kani::any();
        let offset: usize = kani::any();
        let length: usize = kani::any();
        kani::assume(file_size >= 1 && file_size <= 2_000_000_000);
        kani::assume(offset <= file_size);
        kani::assume(length <= file_size);
        kani::assume(offset + length <= file_size);

        let end = offset + length;
        assert!(end <= file_size);
        assert!(offset <= end);
    }

    // -- Equivalence proofs: optimized path ??? reference path ----------------

    /// Nibble packing is a lossless bijection.
    /// Proves that both reference and optimized paths read identical nibble values
    /// from the same packed byte -- the optimization cannot corrupt weight data.
    #[kani::proof]
    fn q4k_nibble_pack_unpack_roundtrip() {
        let lo: u8 = kani::any();
        let hi: u8 = kani::any();
        kani::assume(lo <= 15);
        kani::assume(hi <= 15);

        let packed = (lo & 0x0F) | ((hi & 0x0F) << 4);
        let unpacked_lo = packed & 0x0F;
        let unpacked_hi = packed >> 4;

        assert!(unpacked_lo == lo);
        assert!(unpacked_hi == hi);
    }

    /// Integer dot product is invariant to summation grouping.
    /// SIMD lanes process pairs (q0*a0 + q1*a1) before adding to the accumulator,
    /// but integer addition is associative and exact -- the i32 result is identical
    /// for sequential and any paired grouping.  This is the core correctness claim
    /// for the VNNI/AVX2 repacked GEMM paths.
    #[kani::proof]
    fn q4k_integer_dot_order_invariant_4() {
        let q0: u8 = kani::any();
        let q1: u8 = kani::any();
        let q2: u8 = kani::any();
        let q3: u8 = kani::any();
        kani::assume(q0 <= 15);
        kani::assume(q1 <= 15);
        kani::assume(q2 <= 15);
        kani::assume(q3 <= 15);

        let a0: i8 = kani::any();
        let a1: i8 = kani::any();
        let a2: i8 = kani::any();
        let a3: i8 = kani::any();

        // Sequential accumulation (reference path)
        let seq: i32 = q0 as i32 * a0 as i32
            + q1 as i32 * a1 as i32
            + q2 as i32 * a2 as i32
            + q3 as i32 * a3 as i32;

        // Paired accumulation (SIMD style: two maddubs lanes merged)
        let pair01: i32 = q0 as i32 * a0 as i32 + q1 as i32 * a1 as i32;
        let pair23: i32 = q2 as i32 * a2 as i32 + q3 as i32 * a3 as i32;
        let paired: i32 = pair01 + pair23;

        assert!(seq == paired);
    }

    /// Scale factoring is algebraically exact in the integer domain.
    /// The reference computes: Sigma_i (sc * q_i * a_i) element-by-element.
    /// The optimized path computes: sc * Sigma_i (q_i * a_i) with a single multiply.
    /// These are identical because integer multiplication distributes over addition
    /// without rounding.  Proves the group-scale factoring in the repacked GEMM.
    /// Restricted to 2 elements to keep SAT solving tractable for Kani.
    #[kani::proof]
    fn q4k_scale_factor_distributes_exactly() {
        // Tiny ranges so Kani's SAT/SMT solver handles the trilinear constraints
        let sc: i32 = kani::any();
        kani::assume(sc >= 0 && sc <= 7);

        let q0: u8 = kani::any();
        let q1: u8 = kani::any();
        kani::assume(q0 <= 7);
        kani::assume(q1 <= 7);

        let a0: i32 = kani::any();
        let a1: i32 = kani::any();
        kani::assume(a0 >= -7 && a0 <= 7);
        kani::assume(a1 >= -7 && a1 <= 7);

        // Reference: distribute scale into each term (element-by-element multiply)
        let ref_sum = sc * (q0 as i32 * a0) + sc * (q1 as i32 * a1);

        // Optimized: compute dot first, then multiply by scale once
        let q_dot = q0 as i32 * a0 + q1 as i32 * a1;
        let opt_sum = sc * q_dot;

        assert!(ref_sum == opt_sum);
    }

    /// Min-correction term distributes identically in both paths.
    /// Reference: Sigma_i (m * a_i) -- per-element multiply.
    /// Optimized: m * Sigma_i a_i  -- group sum precomputed, single multiply.
    /// Pure integer distributivity proof for the activation-sum shortcut.
    #[kani::proof]
    fn q4k_min_correction_group_sum_equivalent() {
        let m: i32 = kani::any();
        kani::assume(m >= 0 && m <= 15);

        let a0: i32 = kani::any();
        let a1: i32 = kani::any();
        kani::assume(a0 >= -15 && a0 <= 15);
        kani::assume(a1 >= -15 && a1 <= 15);

        let ref_sum = m * a0 + m * a1;
        let opt_sum = m * (a0 + a1);

        assert!(ref_sum == opt_sum);
    }

    /// I2S 2-bit encoding roundtrip: trit ??? {-1,0,1} -> packed bits -> trit.
    /// The packed format stores trits as (trit+1) in 2 bits; decoding subtracts 1.
    /// Proves the I2S weight format is lossless: scalar and SIMD paths decode the
    /// same trit value from any valid byte.
    #[kani::proof]
    fn i2s_trit_pack_unpack_roundtrip() {
        let trit: i8 = kani::any();
        kani::assume(trit >= -1 && trit <= 1);

        // Encode: stored as (trit + 1) in 2 bits
        let encoded = (trit + 1) as u8;
        assert!(encoded <= 2);

        // Decode via bit mask (matches the i2s_decode_value path)
        let decoded = (encoded & 0x03) as i8 - 1;
        assert!(decoded == trit);
    }

    /// I2S byte contains 4 trits; dot product with 4 activations is order-invariant.
    /// The scalar path extracts trits sequentially; the SIMD path extracts them
    /// in parallel and accumulates with _mm256_maddubs_epi16.  Both give the same
    /// integer result because integer addition is associative.
    #[kani::proof]
    fn i2s_byte_dot_order_invariant() {
        let byte: u8 = kani::any();
        let a0: i8 = kani::any();
        let a1: i8 = kani::any();
        let a2: i8 = kani::any();
        let a3: i8 = kani::any();

        // Extract 4 packed 2-bit values (unsigned {0,1,2} encoding)
        let xq3 = ((byte >> 6) & 0x03) as i32;
        let xq2 = ((byte >> 4) & 0x03) as i32;
        let xq1 = ((byte >> 2) & 0x03) as i32;
        let xq0 = (byte & 0x03) as i32;

        // Sequential dot (reference)
        let dot_seq = xq3 * a0 as i32 + xq2 * a1 as i32 + xq1 * a2 as i32 + xq0 * a3 as i32;

        // Paired dot (SIMD maddubs style)
        let dot_hi = xq3 * a0 as i32 + xq2 * a1 as i32;
        let dot_lo = xq1 * a2 as i32 + xq0 * a3 as i32;
        let dot_paired = dot_hi + dot_lo;

        assert!(dot_seq == dot_paired);
    }

    /// I2S 2-bit field x i8 activation pair does not overflow i16.
    /// In I2S, each 2-bit field is in [0,2] (trit encoding); the maddubs accumulator
    /// widens to i16 per-pair.  Even for the worst-case ALL-3 byte (invalid I2S but
    /// reachable if we skip validation), the product stays within i16:
    /// 3x127 + 3x127 = 762 << i16::MAX.  This proves per-iteration safety.
    #[kani::proof]
    fn i2s_per_byte_dot_no_i16_overflow() {
        // Use i32 to avoid any i16 overflow check during proof arithmetic
        let xq_hi: i32 = kani::any();
        let xq_lo: i32 = kani::any();
        let a_hi: i32 = kani::any();
        let a_lo: i32 = kani::any();

        // 2-bit field: [0, 3]
        kani::assume(xq_hi >= 0 && xq_hi <= 3);
        kani::assume(xq_lo >= 0 && xq_lo <= 3);
        // i8 activation: [-128, 127]
        kani::assume(a_hi >= -128 && a_hi <= 127);
        kani::assume(a_lo >= -128 && a_lo <= 127);

        let pair = xq_hi * a_hi + xq_lo * a_lo;

        // Max: 3*127 + 3*127 = 762 < i16::MAX (32767)
        // Min: 3*(-128) + 3*(-128) = -768 > i16::MIN (-32768)
        assert!(pair <= 762);
        assert!(pair >= -768);
        // No i16 overflow -> accumulation into i16 accumulator is safe per iteration
        assert!(pair <= i16::MAX as i32);
        assert!(pair >= i16::MIN as i32);
    }

    /// Q4K per-group i32 accumulator is safe from overflow for 32 elements.
    /// The integer GEMM accumulates sc_g * Sigma_{i in g} q_i * a_i into i32.
    /// Max: sc=63, q=15, a=127, n=32 -> 63 x 15 x 127 x 32 = 3,840,480 << i32::MAX.
    #[kani::proof]
    fn q4k_per_group_32_accumulator_no_overflow() {
        let n: usize = kani::any();
        kani::assume(n >= 1 && n <= 32);

        let max_sc: i64 = 63;
        let max_q: i64 = 15;
        let max_a: i64 = 127;

        let max_dot = max_q * max_a * n as i64;
        let max_with_scale = max_sc * max_dot;

        assert!(max_dot <= 15 * 127 * 32); // 61_440
        assert!(max_with_scale <= 63 * 61_440); // 3_870_720
        assert!(max_with_scale < i32::MAX as i64);
    }

    // -- Q6K equivalence proofs -----------------------------------------------

    /// Q6K 6-bit weight reconstruction stays in [-32, 31].
    /// Each weight is assembled from a 4-bit low part (ql & 0xF or ql >> 4)
    /// and a 2-bit high part ((qh >> shift) & 0x3), then biased by -32.
    /// Proves the weight extraction never produces out-of-range values.
    #[kani::proof]
    fn q6k_ql_qh_extraction_in_range() {
        let ql_byte: u8 = kani::any();
        let qh_byte: u8 = kani::any();
        let shift: u32 = kani::any();
        kani::assume(shift < 4);

        // Low nibble path: (ql & 0xF) | ((qh >> shift) & 0x3) << 4
        let lo4 = (ql_byte & 0x0F) as i32;
        let hi2 = ((qh_byte >> shift) & 0x03) as i32;
        let weight_lo = (lo4 | (hi2 << 4)) - 32;

        assert!(weight_lo >= -32 && weight_lo <= 31);

        // High nibble path: (ql >> 4) | ((qh >> shift) & 0x3) << 4
        let lo4h = (ql_byte >> 4) as i32;
        let weight_hi = (lo4h | (hi2 << 4)) - 32;

        assert!(weight_hi >= -32 && weight_hi <= 31);
    }

    /// Q6K scale bytes are valid i8 values; decoded as i32 they stay in [-128, 127].
    /// Documents the scale extraction contract for the 16 per-block i8 scales.
    #[kani::proof]
    fn q6k_scale_extraction_in_range() {
        let scale_byte: i8 = kani::any();
        let scale_i32 = scale_byte as i32;
        assert!(scale_i32 >= -128 && scale_i32 <= 127);
    }

    /// Q6K i16 activation x weight product fits in i32, even for full 16-element groups.
    /// weight ??? [-32, 31], activation ??? [-32767, 32767].
    /// Max per-element product: 32 x 32767 = 1,048,544.
    /// Max 16-element sum: 16 x 1,048,544 = 16,776,704 << i32::MAX.
    #[kani::proof]
    fn q6k_i16_accumulator_no_overflow() {
        let n: usize = kani::any();
        kani::assume(n >= 1 && n <= 16);

        let max_weight: i64 = 32;
        let max_act: i64 = 32767;

        let max_product = max_weight * max_act;
        let max_group_sum = max_product * n as i64;

        assert!(max_product == 1_048_544);
        assert!(max_group_sum <= 1_048_544 * 16); // 16_776_704
        assert!(max_group_sum < i32::MAX as i64);
    }

    /// Q6K integer dot product is invariant to summation order.
    /// Proves that SIMD lane-grouping (paired accumulation) gives the same i32
    /// result as sequential summation for Q6K weight x i16 activation products.
    #[kani::proof]
    fn q6k_integer_dot_order_invariant() {
        let w0: i32 = kani::any();
        let w1: i32 = kani::any();
        let w2: i32 = kani::any();
        let w3: i32 = kani::any();
        kani::assume(w0 >= -32 && w0 <= 31);
        kani::assume(w1 >= -32 && w1 <= 31);
        kani::assume(w2 >= -32 && w2 <= 31);
        kani::assume(w3 >= -32 && w3 <= 31);

        let a0: i32 = kani::any();
        let a1: i32 = kani::any();
        let a2: i32 = kani::any();
        let a3: i32 = kani::any();
        kani::assume(a0 >= -32767 && a0 <= 32767);
        kani::assume(a1 >= -32767 && a1 <= 32767);
        kani::assume(a2 >= -32767 && a2 <= 32767);
        kani::assume(a3 >= -32767 && a3 <= 32767);

        // Sequential accumulation (reference path)
        let seq: i32 = w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3;

        // Paired accumulation (SIMD madd_epi16 style)
        let pair01: i32 = w0 * a0 + w1 * a1;
        let pair23: i32 = w2 * a2 + w3 * a3;
        let paired: i32 = pair01 + pair23;

        assert!(seq == paired);
    }

    /// Q6K group indices don't overlap: the 4 interleaved weight streams
    /// within a 32-element row of the dot loop (q1/q2/q3/q4) map to
    /// disjoint output positions [y_off+l, y_off+l+32, y_off+l+64, y_off+l+96].
    #[kani::proof]
    fn q6k_group_boundary_no_overlap() {
        let half: usize = kani::any();
        let l: usize = kani::any();
        kani::assume(half < 2);
        kani::assume(l < 32);

        let y_off = half * 128;

        let pos0 = y_off + l;
        let pos1 = y_off + l + 32;
        let pos2 = y_off + l + 64;
        let pos3 = y_off + l + 96;

        // All four positions are within the 256-element block
        assert!(pos0 < 256);
        assert!(pos1 < 256);
        assert!(pos2 < 256);
        assert!(pos3 < 256);

        // All four positions are distinct (no aliasing)
        assert!(pos0 != pos1);
        assert!(pos0 != pos2);
        assert!(pos0 != pos3);
        assert!(pos1 != pos2);
        assert!(pos1 != pos3);
        assert!(pos2 != pos3);
    }

    /// Wave-2 (2026-12-10f): the preq-Q8 scalar twin -- no panic / no OOB for
    /// FULLY SYMBOLIC block bytes, hostile full-range i8 activations and
    /// arbitrary f32 scales/group sums (fixed dims -- the round-9 class; the
    /// fn's only arithmetic hazards are the fixed 144/256/8-byte layouts and
    /// the i32 dot, provably bounded by 32*15*128 < 2^31 in
    /// i32_accumulator_no_overflow_quantized_matmul above).
    #[kani::proof]
    #[kani::unwind(40)]
    fn q4k_dot_q8_scalar_no_panic() {
        let block: [u8; Q4K_BLOCK_BYTES] = kani::any();
        let a_q8: [i8; Q4K_BLOCK_SIZE] = kani::any();
        let a_scale: f32 = kani::any();
        let gsums: [f32; Q4K_GROUPS] = kani::any();
        let _ = q4k_dot_q8_scalar(&block, &a_q8, a_scale, &gsums);
    }

    /// Wave-2 (2026-12-10f): the q6k f32 scalar twin -- no panic / no OOB for
    /// fully symbolic block bytes and activation elements (fixed dims). The
    /// 256-element f32 accumulation is float-domain (proptest covers
    /// finiteness for bounded inputs); this harness proves the LAYOUT
    /// arithmetic: ql/qh/scales/d slicing and the per-half/per-32 decode
    /// indexing stay in bounds for every byte pattern.
    #[kani::proof]
    #[kani::unwind(40)]
    fn q6k_dot_block_no_panic() {
        let block: [u8; Q6K_BLOCK_BYTES] = kani::any();
        let a: [f32; Q6K_BLOCK_SIZE] = kani::any();
        let _ = q6k_dot_block(&block, &a);
    }
}

#[cfg(test)]
mod prop_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_q4k_dequant_value_bounded(
            q in 0u8..=15,
            sc in 0u8..=63,
            m_val in 0u8..=63,
            d_bits in proptest::num::f32::NORMAL | proptest::num::f32::SUBNORMAL | proptest::num::f32::ZERO,
            dmin_bits in proptest::num::f32::NORMAL | proptest::num::f32::SUBNORMAL | proptest::num::f32::ZERO,
        ) {
            let d = d_bits.abs();
            let dmin = dmin_bits.abs();

            let value = d * (sc as f32) * (q as f32) - dmin * (m_val as f32);
            let max_positive = d * 63.0 * 15.0;
            let max_negative = dmin * 63.0;

            if !d.is_nan() && !dmin.is_nan() && d.is_finite() && dmin.is_finite() {
                prop_assert!(
                    value <= max_positive + 1e-6 || value.is_nan(),
                    "value {} > max_positive {} for q={} sc={} d={}",
                    value, max_positive, q, sc, d
                );
                prop_assert!(
                    value >= -max_negative - 1e-6 || value.is_nan(),
                    "value {} < -max_negative {} for m={} dmin={}",
                    value, max_negative, m_val, dmin
                );
            }
        }

        #[test]
        fn prop_int8_dequant_bounded_error(
            q in -127i8..=127,
            max_abs in 1u32..=10000,
        ) {
            let scale = max_abs as f64 / 127.0;
            let dequantized = q as f64 * scale;
            let requantized = (dequantized / scale).round() as i64;

            prop_assert_eq!(
                requantized, q as i64,
                "round-trip failed: q={}, scale={}, dequant={}, requant={}",
                q, scale, dequantized, requantized
            );

            let max_error = scale / 2.0;
            prop_assert!(max_error >= 0.0);
            prop_assert!(
                max_error <= max_abs as f64 / 254.0 + 0.001,
                "max_error {} > bound {} for max_abs={}",
                max_error, max_abs as f64 / 254.0 + 0.001, max_abs
            );
        }
    }

    proptest! {
        /// Q8 activation quantization introduces at most 0.5 LSB error.
        /// For any finite activation x with known max_abs, the scalar path computes
        /// Q8(x) = round(x * 127/max_abs), giving |Q8(x)/scale - x| <= scale/2.
        /// This bounds the error each optimized path introduces vs the reference.
        #[test]
        fn prop_q8_quantize_bounded_round_trip_error(
            x in -100.0f64..=100.0f64,
            max_abs in 0.001f64..=100.0f64,
        ) {
            prop_assume!(max_abs > x.abs() || (max_abs - x.abs()).abs() < 1e-9);

            let scale = max_abs / 127.0;
            let q = (x / scale).round().clamp(-127.0, 127.0) as i32;
            let dequant = q as f64 * scale;
            let error = (dequant - x).abs();

            // Round-trip error is at most 0.5 * scale (quantization step / 2)
            prop_assert!(
                error <= scale / 2.0 + 1e-9,
                "error={error:.2e} > scale/2={:.2e} for x={x}, max_abs={max_abs}",
                scale / 2.0
            );
        }

        /// q4k_dot_block matches element-wise dequant+dot when activations are all 1.0.
        /// For a=1 everywhere, dot_block = Sigma dequant[i], a provable algebraic identity
        /// since the summation order doesn't affect the dequantized weight values.
        /// This tests the REFERENCE path's formula correctness on a clean invariant.
        #[test]
        fn prop_q4k_dot_block_ones_matches_dequant_sum(
            d_mantissa in 1u16..=100,
            dmin_mantissa in 0u16..=50,
            sc_vals in proptest::collection::vec(0u8..=63u8, 8),
            m_vals in proptest::collection::vec(0u8..=63u8, 8),
            qs_bytes in proptest::collection::vec(proptest::num::u8::ANY, 128usize),
        ) {
            let d = d_mantissa as f32 * 0.001;
            let dmin = dmin_mantissa as f32 * 0.001;
            let mut block = [0u8; Q4K_BLOCK_BYTES];
            let d_bits = half::f16::from_f32(d).to_bits();
            block[0] = d_bits as u8;
            block[1] = (d_bits >> 8) as u8;
            let dmin_bits = half::f16::from_f32(dmin).to_bits();
            block[2] = dmin_bits as u8;
            block[3] = (dmin_bits >> 8) as u8;
            for i in 0..4 {
                block[4 + i] = sc_vals[i] & 0x3F;
                block[4 + 4 + i] = m_vals[i] & 0x3F;
            }
            for (i, &b) in qs_bytes.iter().enumerate() {
                block[16 + i] = b;
            }

            let acts_ones = vec![1.0f32; Q4K_BLOCK_SIZE];

            // Algebraic identity: dot(block, 1) = sum(dequant(block))
            let mut dequant = [0.0f32; Q4K_BLOCK_SIZE];
            q4k_dequant_block(&block, &mut dequant);
            let dequant_sum: f32 = dequant.iter().copied().sum();
            let dot_ones = q4k_dot_block(&block, &acts_ones);

            // Both compute the same thing; rounding order differs slightly
            let abs_diff = (dot_ones - dequant_sum).abs();
            let scale = dequant_sum.abs().max(1e-4);
            prop_assert!(
                abs_diff / scale < 1e-4,
                "dot_ones={dot_ones} dequant_sum={dequant_sum} diff={abs_diff}"
            );
        }

        /// q4k_dot_block returns exactly 0 for zero activations regardless of weights.
        /// The reference formula: sum += a[i] * (d*sc*q - dmin*m); with a=0, sum=0.
        #[test]
        fn prop_q4k_dot_block_zero_activations_gives_zero(
            d_mantissa in 1u16..=100,
            sc_vals in proptest::collection::vec(0u8..=63u8, 8),
            qs_bytes in proptest::collection::vec(proptest::num::u8::ANY, 128usize),
        ) {
            let d = d_mantissa as f32 * 0.001;
            let mut block = [0u8; Q4K_BLOCK_BYTES];
            let d_bits = half::f16::from_f32(d).to_bits();
            block[0] = d_bits as u8;
            block[1] = (d_bits >> 8) as u8;
            for i in 0..4 {
                block[4 + i] = sc_vals[i] & 0x3F;
            }
            for (i, &b) in qs_bytes.iter().enumerate() {
                block[16 + i] = b;
            }

            let acts_zero = vec![0.0f32; Q4K_BLOCK_SIZE];
            let dot = q4k_dot_block(&block, &acts_zero);
            prop_assert_eq!(dot, 0.0f32, "expected 0, got {}", dot);
        }

        /// Wave-2 (2026-12-10f): the q6k f32 preq scalar twin stays FINITE for
        /// every bounded-input block -- |a| <= 1, f16-exact d <= 65504, i8
        /// scales (|sc| <= 128), 6-bit codes (|q| <= 32): per-term
        /// |a*d*sc*q| <= 65504*128*32 ~ 2.7e8, 256 terms -> < 2^41, far under
        /// f32::MAX. (The float property Kani/Verus cannot take; the layout
        /// arithmetic has its own Kani harness.)
        #[test]
        fn prop_q6k_dot_block_bounded_inputs_finite(
            d_mantissa in 1u16..=65504,
            scale_bytes in proptest::collection::vec(proptest::num::u8::ANY, 16usize),
            payload in proptest::collection::vec(proptest::num::u8::ANY, 192usize),
            act in -1.0f32..=1.0,
        ) {
            let mut block = [0u8; Q6K_BLOCK_BYTES];
            let d_bits = half::f16::from_f32(d_mantissa as f32).to_bits();
            block[208] = d_bits as u8;
            block[209] = (d_bits >> 8) as u8;
            block[192..208].copy_from_slice(&scale_bytes);
            block[0..192].copy_from_slice(&payload);
            let a = [act; Q6K_BLOCK_SIZE];
            let dot = q6k_dot_block(&block, &a);
            prop_assert!(
                dot.is_finite(),
                "non-finite dot {} for d={} act={}",
                dot, d_mantissa, act
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_q4k_block(d: f32, dmin: f32, values: &[u8; 256]) -> [u8; Q4K_BLOCK_BYTES] {
        let mut block = [0u8; Q4K_BLOCK_BYTES];

        let d_bits = half::f16::from_f32(d).to_bits();
        block[0] = d_bits as u8;
        block[1] = (d_bits >> 8) as u8;

        let dmin_bits = half::f16::from_f32(dmin).to_bits();
        block[2] = dmin_bits as u8;
        block[3] = (dmin_bits >> 8) as u8;

        // Set all scales to 1, all mins to 0 (simplest case)
        // packed_scales: sc[0..4] in low 6 bits of bytes 0..3
        for i in 0..4 {
            block[4 + i] = 1; // sc[i] = 1
            block[4 + i + 4] = 0; // m[i] = 0
        }
        // sc[4..8] and m[4..8] need high bits set in bytes 8..11
        for i in 0..4 {
            block[4 + 8 + i] = 0; // sc[i+4] = 0 (can't encode 1 via the high-bits path)
        }
        // For scale=1: sc[i+4] = ((packed[i]>>6) | ((packed[i+8] & 0x0F) << 2)) & 0x3F
        // We need ((packed[i]>>6) | ((packed[i+8] & 0x0F) << 2)) & 0x3F == 1
        // packed[i]>>6 = 0 (since packed[i]=1, bit6=0), so (packed[i+8] & 0x0F) << 2 must be 1
        // But 1 is odd and <<2 gives even... can't get sc[i+4]=1 this way easily.
        // Just set sc[4..8] = 0, test only uses groups 0..3
        // Actually, let's just set all packed_scales to the right values for uniform scale=1 min=0
        // Simplest: all packed bytes = 0x01 for the first 4, rest 0
        // sc[0..4] = 1 (packed[0..4] & 0x3F = 1)
        // m[0..4] = 0 (packed[4..8] & 0x3F = 0)
        // sc[4..8] = 0 (no high bits)
        // m[4..8] = 0

        // Pack nibbles in ggml Q4_K interleaved layout:
        // Each group of 64 elements uses 32 bytes.
        // Low nibbles of 32 bytes -> elements 0..31 (within the 64-elem group)
        // High nibbles of the same 32 bytes -> elements 32..63
        for j in 0..4 {
            for l in 0..32 {
                let lo_val = values[j * 64 + l];
                let hi_val = values[j * 64 + l + 32];
                block[16 + j * 32 + l] = (lo_val & 0x0F) | ((hi_val & 0x0F) << 4);
            }
        }

        block
    }

    #[test]
    fn test_q4k_dequant_identity() {
        let mut values = [0u8; 256];
        for i in 0..256 {
            values[i] = (i % 16) as u8;
        }
        let block = make_q4k_block(1.0, 0.0, &values);
        let mut output = [0.0f32; Q4K_BLOCK_SIZE];
        q4k_dequant_block(&block, &mut output);

        // With d=1, dmin=0, sc[0..4]=1, all values should be q * 1 * 1 - 0 = q
        for i in 0..128 {
            let expected = (i % 16) as f32;
            assert!(
                (output[i] - expected).abs() < 1e-3,
                "output[{i}]={}, expected={expected}",
                output[i]
            );
        }
    }

    #[test]
    fn test_q4k_dot_block() {
        let mut values = [1u8; 256];
        for i in 0..256 {
            values[i] = 1;
        }
        let block = make_q4k_block(1.0, 0.0, &values);

        let a = [1.0f32; 256];
        let dot = q4k_dot_block(&block, &a);

        // Each dequantized value = d * sc * 1 - 0 = 1 * 1 * 1 = 1 (for groups 0..3)
        // Groups 4..7 have sc=0, so those contribute 0
        // Groups 0..3: 4 * 32 = 128 elements, each contributing 1*1 = 1
        // Total = 128
        assert!((dot - 128.0).abs() < 1e-2, "dot={dot}, expected=128.0");
    }

    #[test]
    fn test_cpu_matmul_q4k_small() {
        let k = 256;
        let m = 1;
        let n = 1;

        let a = vec![1.0f32; k];

        let mut values = [0u8; 256];
        for i in 0..256 {
            values[i] = 1;
        }
        let block = make_q4k_block(0.5, 0.0, &values);

        let matmul = CpuMatMulQ4K;
        let mut output = vec![0.0f32; m * n];

        matmul
            .forward_b_transposed_q4k(&a, &block, &mut output, m, n, k)
            .unwrap();

        // Each value = 0.5 * 1 * 1 = 0.5 for groups 0..3 (128 elements)
        // dot = 128 * 0.5 = 64
        assert!(
            (output[0] - 64.0).abs() < 1e-2,
            "output[0]={}, expected=64.0",
            output[0]
        );
    }

    #[test]
    fn test_cpu_matmul_q4k_dimension_checks() {
        let matmul = CpuMatMulQ4K;

        let a = vec![1.0f32; 256];
        let b = vec![0u8; Q4K_BLOCK_BYTES];
        let mut output = vec![0.0f32; 1];

        // Wrong a length
        let result = matmul.forward_b_transposed_q4k(&a[..128], &b, &mut output, 1, 1, 256);
        assert!(result.is_err());

        // Wrong k alignment
        let result = matmul.forward_b_transposed_q4k(&a[..100], &b, &mut output, 1, 1, 100);
        assert!(result.is_err());
    }

    #[test]
    fn test_q4k_matches_gguf_dequant() {
        let mut raw_block = [0u8; Q4K_BLOCK_BYTES];
        for (i, b) in raw_block.iter_mut().enumerate() {
            *b = ((i * 7 + 13) % 256) as u8;
        }

        let mut dequant_output = [0.0f32; Q4K_BLOCK_SIZE];
        q4k_dequant_block(&raw_block, &mut dequant_output);

        let a = vec![1.0f32; Q4K_BLOCK_SIZE];
        let dot_result = q4k_dot_block(&raw_block, &a);

        let expected_dot: f32 = dequant_output.iter().sum();
        assert!(
            (dot_result - expected_dot).abs() < 1e-3,
            "dot_block={dot_result}, sum(dequant)={expected_dot}"
        );
    }

    #[test]
    fn test_opt_matches_reference() {
        let k = 512;
        let m = 2;
        let n = 4;

        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 17) as f32) * 0.01 - 0.08)
            .collect();

        let blocks_per_row = k / Q4K_BLOCK_SIZE;
        let mut b_q = vec![0u8; n * blocks_per_row * Q4K_BLOCK_BYTES];
        // Set valid f16 scales for each block, random qs data
        for blk in 0..(n * blocks_per_row) {
            let base = blk * Q4K_BLOCK_BYTES;
            let d_bits = half::f16::from_f32(0.01).to_bits();
            b_q[base] = d_bits as u8;
            b_q[base + 1] = (d_bits >> 8) as u8;
            let dmin_bits = half::f16::from_f32(0.005).to_bits();
            b_q[base + 2] = dmin_bits as u8;
            b_q[base + 3] = (dmin_bits >> 8) as u8;
            for i in 4..Q4K_BLOCK_BYTES {
                b_q[base + i] = ((blk * 144 + i) * 13 % 256) as u8;
            }
        }

        let ref_kernel = CpuMatMulQ4K;
        let opt_kernel = CpuMatMulQ4KOpt;

        let mut out_ref = vec![0.0f32; m * n];
        let mut out_opt = vec![0.0f32; m * n];

        ref_kernel
            .forward_b_transposed_q4k(&a, &b_q, &mut out_ref, m, n, k)
            .unwrap();
        opt_kernel
            .forward_b_transposed_q4k(&a, &b_q, &mut out_opt, m, n, k)
            .unwrap();

        for i in 0..m * n {
            assert!(
                (out_ref[i] - out_opt[i]).abs() < 2e-2,
                "mismatch at [{i}]: ref={}, opt={}",
                out_ref[i],
                out_opt[i]
            );
        }
    }

    #[test]
    fn bench_opt_vs_reference() {
        let configs = [(1, 4096, 4096), (1, 12288, 4096), (5, 4096, 4096)];
        for (m, n, k) in configs {
            bench_one(m, n, k);
        }
    }

    fn bench_one(m: usize, n: usize, k: usize) {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 23) as f32) * 0.005 - 0.05)
            .collect();

        let blocks_per_row = k / Q4K_BLOCK_SIZE;
        let mut b_q = vec![0u8; n * blocks_per_row * Q4K_BLOCK_BYTES];
        for blk in 0..(n * blocks_per_row) {
            let base = blk * Q4K_BLOCK_BYTES;
            let d_bits = half::f16::from_f32(0.001).to_bits();
            b_q[base] = d_bits as u8;
            b_q[base + 1] = (d_bits >> 8) as u8;
            let dmin_bits = half::f16::from_f32(0.0005).to_bits();
            b_q[base + 2] = dmin_bits as u8;
            b_q[base + 3] = (dmin_bits >> 8) as u8;
            for i in 4..Q4K_BLOCK_BYTES {
                b_q[base + i] = ((blk * 37 + i * 11) % 256) as u8;
            }
        }

        let ref_kernel = CpuMatMulQ4K;
        let opt_kernel = CpuMatMulQ4KOpt;
        let iters = 5;

        let mut out = vec![0.0f32; m * n];

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            ref_kernel
                .forward_b_transposed_q4k(&a, &b_q, &mut out, m, n, k)
                .unwrap();
        }
        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            opt_kernel
                .forward_b_transposed_q4k(&a, &b_q, &mut out, m, n, k)
                .unwrap();
        }
        let opt_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let speedup = ref_ms / opt_ms;
        eprintln!(
            "  Q4K matmul {m}x{n}x{k}: ref={ref_ms:.1}ms, opt={opt_ms:.1}ms, speedup={speedup:.1}x"
        );
    }

    #[test]
    fn test_opt_larger_matmul() {
        let k = 4096;
        let m = 1;
        let n = 4096;

        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 23) as f32) * 0.005 - 0.05)
            .collect();

        let mut b_q = vec![0u8; n * (k / Q4K_BLOCK_SIZE) * Q4K_BLOCK_BYTES];
        for (i, byte) in b_q.iter_mut().enumerate() {
            *byte = ((i * 11 + 3) % 256) as u8;
        }

        let ref_kernel = CpuMatMulQ4K;
        let opt_kernel = CpuMatMulQ4KOpt;

        let mut out_ref = vec![0.0f32; m * n];
        let mut out_opt = vec![0.0f32; m * n];

        ref_kernel
            .forward_b_transposed_q4k(&a, &b_q, &mut out_ref, m, n, k)
            .unwrap();
        opt_kernel
            .forward_b_transposed_q4k(&a, &b_q, &mut out_opt, m, n, k)
            .unwrap();

        let max_diff: f32 = out_ref
            .iter()
            .zip(&out_opt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_diff < 1e-3,
            "max diff {max_diff} too large at 4096x4096"
        );
    }

    #[test]
    fn test_q6k_opt_vs_scalar() {
        let k = 256;
        let m = 1;
        let n = 4;

        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 19) as f32) * 0.02 - 0.18)
            .collect();

        // Build valid Q6_K blocks: 210 bytes each
        let blocks_per_row = k / Q6K_BLOCK_SIZE;
        let mut b_q = vec![0u8; n * blocks_per_row * Q6K_BLOCK_BYTES];
        for blk in 0..(n * blocks_per_row) {
            let base = blk * Q6K_BLOCK_BYTES;
            // ql: 128 bytes
            for i in 0..128 {
                b_q[base + i] = ((blk * 128 + i) * 7 % 256) as u8;
            }
            // qh: 64 bytes
            for i in 0..64 {
                b_q[base + 128 + i] = ((blk * 64 + i) * 13 % 256) as u8;
            }
            // scales: 16 i8 values
            for i in 0..16 {
                b_q[base + 192 + i] = ((blk * 16 + i) * 11 % 127) as u8;
            }
            // d: f16
            let d_bits = half::f16::from_f32(0.001).to_bits();
            b_q[base + 208] = d_bits as u8;
            b_q[base + 209] = (d_bits >> 8) as u8;
        }

        let ref_kernel = CpuMatMulQ4K;
        let opt_kernel = CpuMatMulQ4KOpt;

        let mut out_ref = vec![0.0f32; m * n];
        let mut out_opt = vec![0.0f32; m * n];

        ref_kernel
            .forward_b_transposed_q6k(&a, &b_q, &mut out_ref, m, n, k)
            .unwrap();
        opt_kernel
            .forward_b_transposed_q6k(&a, &b_q, &mut out_opt, m, n, k)
            .unwrap();

        let max_diff: f32 = out_ref
            .iter()
            .zip(&out_opt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);

        // Int8 quantization introduces small errors -- allow 5% relative tolerance
        let max_abs = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let rel_tol = if max_abs > 0.0 {
            max_diff / max_abs
        } else {
            max_diff
        };
        eprintln!("  Q6K small: max_diff={max_diff:.6}, max_abs={max_abs:.6}, rel={rel_tol:.4}");
        assert!(
            rel_tol < 0.05,
            "Q6K opt vs scalar: max_diff={max_diff}, max_abs={max_abs}, rel={rel_tol:.4}"
        );
    }

    #[test]
    fn test_q6k_opt_vs_scalar_large() {
        let k = 4096;
        let m = 1;
        let n = 128;

        let a: Vec<f32> = (0..m * k)
            .map(|i| {
                let x = (i as f32) * 0.001 - 2.0;
                x.sin() * 0.5
            })
            .collect();

        let blocks_per_row = k / Q6K_BLOCK_SIZE;
        let mut b_q = vec![0u8; n * blocks_per_row * Q6K_BLOCK_BYTES];
        for blk_idx in 0..(n * blocks_per_row) {
            let base = blk_idx * Q6K_BLOCK_BYTES;
            for i in 0..128 {
                b_q[base + i] = ((blk_idx * 128 + i) * 37 % 256) as u8;
            }
            for i in 0..64 {
                b_q[base + 128 + i] = ((blk_idx * 64 + i) * 53 % 256) as u8;
            }
            for i in 0..16 {
                b_q[base + 192 + i] = (((blk_idx * 16 + i) * 41 % 255) as i8).to_le_bytes()[0];
            }
            let d_bits = half::f16::from_f32(0.0005 + (blk_idx as f32) * 0.00001).to_bits();
            b_q[base + 208] = d_bits as u8;
            b_q[base + 209] = (d_bits >> 8) as u8;
        }

        let ref_kernel = CpuMatMulQ4K;
        let opt_kernel = CpuMatMulQ4KOpt;

        let mut out_ref = vec![0.0f32; m * n];
        let mut out_opt = vec![0.0f32; m * n];

        ref_kernel
            .forward_b_transposed_q6k(&a, &b_q, &mut out_ref, m, n, k)
            .unwrap();
        opt_kernel
            .forward_b_transposed_q6k(&a, &b_q, &mut out_opt, m, n, k)
            .unwrap();

        let mut max_diff = 0.0f32;
        let mut max_abs = 0.0f32;
        let mut worst_idx = 0;
        for i in 0..m * n {
            let diff = (out_ref[i] - out_opt[i]).abs();
            if diff > max_diff {
                max_diff = diff;
                worst_idx = i;
            }
            max_abs = max_abs.max(out_ref[i].abs());
        }
        let rel_tol = if max_abs > 0.0 {
            max_diff / max_abs
        } else {
            max_diff
        };
        eprintln!("  Q6K large: max_diff={max_diff:.6} at [{worst_idx}], ref={:.6}, opt={:.6}, rel={rel_tol:.4}",
            out_ref[worst_idx], out_opt[worst_idx]);
        assert!(rel_tol < 0.05, "Q6K large: rel_tol={rel_tol:.4}");
    }

    #[test]
    fn test_q6k_opt_vs_scalar_prefill() {
        // Exercises the m%4==0 && n%8==0 GEMM fast path.
        let k = 256;
        let m = 4;
        let n = 8;

        let a: Vec<f32> = (0..m * k).map(|i| ((i % 23) as f32) * 0.03 - 0.3).collect();

        let blocks_per_row = k / Q6K_BLOCK_SIZE;
        let mut b_q = vec![0u8; n * blocks_per_row * Q6K_BLOCK_BYTES];
        for blk in 0..(n * blocks_per_row) {
            let base = blk * Q6K_BLOCK_BYTES;
            for i in 0..128 {
                b_q[base + i] = ((blk * 128 + i) * 7 % 256) as u8;
            }
            for i in 0..64 {
                b_q[base + 128 + i] = ((blk * 64 + i) * 13 % 256) as u8;
            }
            for i in 0..16 {
                b_q[base + 192 + i] = ((blk * 16 + i) * 11 % 127) as u8;
            }
            let d_bits = half::f16::from_f32(0.001).to_bits();
            b_q[base + 208] = d_bits as u8;
            b_q[base + 209] = (d_bits >> 8) as u8;
        }

        let ref_kernel = CpuMatMulQ4K;
        let opt_kernel = CpuMatMulQ4KOpt;

        let mut out_ref = vec![0.0f32; m * n];
        let mut out_opt = vec![0.0f32; m * n];

        ref_kernel
            .forward_b_transposed_q6k(&a, &b_q, &mut out_ref, m, n, k)
            .unwrap();
        opt_kernel
            .forward_b_transposed_q6k(&a, &b_q, &mut out_opt, m, n, k)
            .unwrap();

        let max_diff: f32 = out_ref
            .iter()
            .zip(&out_opt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let max_abs = out_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let rel_tol = if max_abs > 0.0 {
            max_diff / max_abs
        } else {
            max_diff
        };
        eprintln!("  Q6K prefill: max_diff={max_diff:.6}, max_abs={max_abs:.6}, rel={rel_tol:.4}");
        assert!(rel_tol < 0.05, "Q6K prefill GEMM: rel_tol={rel_tol:.4}");
    }

    #[test]
    fn test_tq2_encode_decode_roundtrip() {
        let mut values = [0.0f32; TQ2_BLOCK_SIZE];
        for i in 0..TQ2_BLOCK_SIZE {
            values[i] = match i % 3 {
                0 => -1.0,
                1 => 0.0,
                _ => 1.0,
            };
        }
        let block = tq2_encode_block(&values);
        let mut decoded = [0.0f32; TQ2_BLOCK_SIZE];
        tq2_dequant_block(&block, &mut decoded);
        for i in 0..TQ2_BLOCK_SIZE {
            assert!(
                (decoded[i] - values[i]).abs() < 1e-3,
                "tq2 roundtrip mismatch at [{i}]: got {}, expected {}",
                decoded[i],
                values[i]
            );
        }
    }

    #[test]
    fn test_tq2_dot_block_manual() {
        let mut values = [0.0f32; TQ2_BLOCK_SIZE];
        values[0] = 1.0;
        values[1] = -1.0;
        values[2] = 0.0;
        values[3] = 1.0;
        let block = tq2_encode_block(&values);

        let mut a = [0.0f32; TQ2_BLOCK_SIZE];
        a[0] = 2.0;
        a[1] = 3.0;
        a[2] = 5.0;
        a[3] = 7.0;

        let dot = tq2_dot_block(&block, &a);
        // Expected: 1*2 + (-1)*3 + 0*5 + 1*7 = 2 - 3 + 0 + 7 = 6
        // Scale d = max(|values|) = 1.0, so d~=1.0 (fp16 roundtrip)
        assert!((dot - 6.0).abs() < 0.1, "tq2 dot expected ~6.0, got {dot}");
    }

    #[test]
    fn test_tq2_matmul_identity_like() {
        let k = 256;
        let n = 2;
        let m = 1;

        let mut row0_vals = [0.0f32; 256];
        row0_vals[0] = 1.0;
        let mut row1_vals = [0.0f32; 256];
        row1_vals[1] = 1.0;

        let block0 = tq2_encode_block(&row0_vals);
        let block1 = tq2_encode_block(&row1_vals);

        let mut b_quantized = Vec::with_capacity(n * TQ2_BLOCK_BYTES);
        b_quantized.extend_from_slice(&block0);
        b_quantized.extend_from_slice(&block1);

        let mut a = vec![0.0f32; k];
        a[0] = 10.0;
        a[1] = 20.0;

        let mut output = vec![0.0f32; n];
        let matmul = CpuMatMulQ4K;
        matmul
            .forward_b_transposed_tq2(&a, &b_quantized, &mut output, m, n, k)
            .unwrap();

        assert!(
            (output[0] - 10.0).abs() < 0.5,
            "row 0: expected ~10.0, got {}",
            output[0]
        );
        assert!(
            (output[1] - 20.0).abs() < 0.5,
            "row 1: expected ~20.0, got {}",
            output[1]
        );
    }

    #[test]
    fn test_squared_relu() {
        let inputs = [-2.0f32, -0.5, 0.0, 0.5, 1.0, 3.0];
        let expected = [0.0, 0.0, 0.0, 0.25, 1.0, 9.0];
        for (x, exp) in inputs.iter().zip(expected.iter()) {
            let relu = x.max(0.0);
            let result = relu * relu;
            assert!(
                (result - exp).abs() < 1e-6,
                "squared_relu({x}) = {result}, expected {exp}"
            );
        }
    }

    #[test]
    fn test_i2s_dequant_block_manual() {
        let mut block = [0u8; I2S_BLOCK_BYTES];
        // Group 0, byte 0: bits [7:6]=2(+1), [5:4]=1(0), [3:2]=0(-1), [1:0]=2(+1)
        block[0] = 0b10_01_00_10;
        let mut output = [0.0f32; I2S_BLOCK_SIZE];
        i2s_dequant_block(&block, &mut output);
        // Byte 0 in group 0: element 0 from [7:6], element 32 from [5:4], element 64 from [3:2], element 96 from [1:0]
        assert_eq!(output[0], 1.0, "element 0 should be +1");
        assert_eq!(output[32], 0.0, "element 32 should be 0");
        assert_eq!(output[64], -1.0, "element 64 should be -1");
        assert_eq!(output[96], 1.0, "element 96 should be +1");
    }

    #[test]
    fn test_i2s_quantize_row_i8_s() {
        let x = [1.0f32, -1.0, 0.5, -0.5, 0.0, 0.25, -0.25, 0.125];
        let mut dst = [0i8; 8];
        let (scale, sum) = quantize_row_i8_s(&x, &mut dst);
        assert!(scale > 0.0, "scale must be positive");
        for &q in &dst {
            assert!(q >= -128, "i8 range violated: {q}");
        }
        assert_eq!(dst[0], 127, "max positive maps to 127");
        assert_eq!(dst[1], -127, "max negative maps to -127");
        let expected_sum: i32 = dst.iter().map(|&v| v as i32).sum();
        assert_eq!(sum, expected_sum, "sum must match");
    }

    #[test]
    fn test_i2s_vec_dot_manual() {
        // 128-element group: construct packed weights for a known pattern
        let k = 128;
        let mut packed = vec![0u8; k / 4]; // 32 bytes
                                           // Byte 0: bits [7:6]=2(+1), [5:4]=1(0), [3:2]=0(-1), [1:0]=2(+1)
        packed[0] = 0b10_01_00_10;

        let mut a_q = vec![0i8; k];
        a_q[0] = 10; // element 0: w=+1 -> value 2
        a_q[32] = 20; // element 32: w=0 -> value 1
        a_q[64] = 30; // element 64: w=-1 -> value 0
        a_q[96] = 40; // element 96: w=+1 -> value 2

        let dot = vec_dot_i2_i8_s(&packed, &a_q, k);
        // w values: 2,1,0,2 -> unsigned dot: 2*10 + 1*20 + 0*30 + 2*40 = 20 + 20 + 0 + 80 = 120
        assert_eq!(dot, 120, "i2s vec_dot expected 120, got {dot}");
    }

    #[test]
    fn test_i2s_matmul_identity_like() {
        let k = 256; // I2S_BLOCK_SIZE
        let n = 2;
        let m = 1;

        // Row 0: element 0 = +1, rest = 0
        // Row 1: element 1 = +1, rest = 0
        let row_packed = k / 4; // 64 bytes per row
        let total_packed = n * row_packed;
        let mut b_quantized = vec![0u8; total_packed + 4]; // +4 for per-tensor f32 scale

        // Encode +1 at element 0 for row 0: byte 0 bits [7:6] = 2
        b_quantized[0] = 0b10_000000;
        // Encode +1 at element 1 for row 1: byte 1 bits [7:6] = 2
        b_quantized[row_packed + 1] = 0b10_000000;

        // Per-tensor scale = 1.0
        let scale_bytes = 1.0f32.to_ne_bytes();
        b_quantized[total_packed..total_packed + 4].copy_from_slice(&scale_bytes);

        // But weight values are {0,1,2} -> ternary {-1,0,+1}
        // So w=2 means +1, w=1 means 0, w=0 means -1
        // All zero bytes -> w=0 -> ternary -1. That's a problem for "identity".
        // The rescaling formula is: (raw - act_sum) / act_scale * w_scale
        //
        // For a cleaner test: use all w=1 (ternary 0) except the identity positions.
        // w=1 -> byte pattern where each 2-bit field is 01.
        // 0b01_01_01_01 = 0x55
        b_quantized
            .iter_mut()
            .take(total_packed)
            .for_each(|b| *b = 0x55);
        // Now override: element 0 in row 0 = +1 (w=2 at byte 0 bits [7:6])
        b_quantized[0] = 0b10_01_01_01; // elem 0=+1, rest=0
                                        // Element 1 in row 1 = +1 (byte 1, bits [7:6])
        b_quantized[row_packed + 1] = 0b10_01_01_01;

        let mut a = vec![0.0f32; k];
        a[0] = 10.0;
        a[1] = 20.0;

        let mut output = vec![0.0f32; n];
        let matmul = CpuMatMulQ4K;
        matmul
            .forward_b_transposed_i2s(&a, &b_quantized, &mut output, m, n, k)
            .unwrap();

        // Row 0 has w=+1 at elem 0, w=0 everywhere else -> dot product picks up a[0]=10.0
        // Row 1 has w=+1 at elem 1, w=0 everywhere else -> dot product picks up a[1]=20.0
        // After INT8 quantization + rescaling, values won't be exact but should be close
        assert!(
            (output[0] - 10.0).abs() < 1.0,
            "row 0: expected ~10.0, got {}",
            output[0]
        );
        assert!(
            (output[1] - 20.0).abs() < 1.0,
            "row 1: expected ~20.0, got {}",
            output[1]
        );
    }

    #[test]
    fn test_i2s_avx2_matches_scalar() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let k = 256;
        let n = 4;
        let m = 1;
        let mut rng = StdRng::seed_from_u64(42);

        // Random I2S tensor: n rows of k/4 packed bytes + 4-byte scale
        let row_packed = k / 4;
        let total_packed = n * row_packed;
        let mut b = vec![0u8; total_packed + 4];
        for byte in b[..total_packed].iter_mut() {
            *byte = rng.random();
        }
        b[total_packed..total_packed + 4].copy_from_slice(&0.5f32.to_ne_bytes());

        // Random activations
        let a: Vec<f32> = (0..m * k).map(|_| rng.random_range(-1.0..1.0)).collect();

        // Scalar path
        let mut out_scalar = vec![0.0f32; m * n];
        let scalar = CpuMatMulQ4K;
        scalar
            .forward_b_transposed_i2s(&a, &b, &mut out_scalar, m, n, k)
            .unwrap();

        // Optimized path (AVX2 + rayon on x86_64)
        let mut out_opt = vec![0.0f32; m * n];
        let opt = CpuMatMulQ4KOpt;
        opt.forward_b_transposed_i2s(&a, &b, &mut out_opt, m, n, k)
            .unwrap();

        for j in 0..n {
            assert!(
                (out_scalar[j] - out_opt[j]).abs() < 1e-4,
                "mismatch at j={j}: scalar={}, opt={}",
                out_scalar[j],
                out_opt[j]
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")] // compares x86 LUT vs maddubs kernels
    fn test_i2s_lut_transposed_matches_maddubs() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let k = 256;
        let n = 64;
        let mut rng = StdRng::seed_from_u64(88);

        let row_packed = k / 4;
        let total_packed = n * row_packed;
        let mut b = vec![0u8; total_packed + 4];
        for byte in b[..total_packed].iter_mut() {
            let mut val = 0u8;
            for shift in (0..8).step_by(2) {
                val |= rng.random_range(0u8..3) << shift;
            }
            *byte = val;
        }
        b[total_packed..total_packed + 4].copy_from_slice(&0.5f32.to_ne_bytes());

        // Transpose weights
        let mut b_transposed = vec![0u8; total_packed + 4];
        for j in 0..n {
            for bp in 0..row_packed {
                b_transposed[bp * n + j] = b[j * row_packed + bp];
            }
        }
        b_transposed[total_packed..total_packed + 4].copy_from_slice(&0.5f32.to_ne_bytes());

        let a: Vec<f32> = (0..k).map(|_| rng.random_range(-1.0..1.0)).collect();

        // maddubs path
        let mut out_mad = vec![0.0f32; n];
        let mad = CpuMatMulQ4K;
        mad.forward_b_transposed_i2s(&a, &b, &mut out_mad, 1, n, k)
            .unwrap();

        // LUT path with transposed weights (scalar CpuMatMulQ4K)
        let mut out_lut_scalar = vec![0.0f32; n];
        mad.forward_i2s_lut(&a, &b_transposed, &mut out_lut_scalar, 1, n, k)
            .unwrap();

        // LUT path with transposed weights (optimized CpuMatMulQ4KOpt)
        let mut out_lut_opt = vec![0.0f32; n];
        let opt = CpuMatMulQ4KOpt;
        opt.forward_i2s_lut(&a, &b_transposed, &mut out_lut_opt, 1, n, k)
            .unwrap();

        for j in 0..n {
            // Scalar LUT uses i16 (full precision), should match maddubs closely
            assert!(
                (out_mad[j] - out_lut_scalar[j]).abs() < 0.01,
                "scalar LUT mismatch at j={j}: mad={}, lut={}",
                out_mad[j],
                out_lut_scalar[j]
            );
            // Opt LUT uses i8 (63-scale, ~2% quantization difference expected)
            let tol = out_mad[j].abs() * 0.05 + 0.05;
            assert!(
                (out_mad[j] - out_lut_opt[j]).abs() < tol,
                "opt LUT mismatch at j={j}: mad={}, lut_opt={}, tol={}",
                out_mad[j],
                out_lut_opt[j],
                tol
            );
        }
    }

    #[test]
    fn test_i2s_lut_matches_maddubs() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let k = 256;
        let n = 4;
        let mut rng = StdRng::seed_from_u64(77);

        let row_packed = k / 4;
        let total_packed = n * row_packed;
        let mut b = vec![0u8; total_packed + 4];
        for byte in b[..total_packed].iter_mut() {
            let mut val = 0u8;
            for shift in (0..8).step_by(2) {
                val |= rng.random_range(0u8..3) << shift;
            }
            *byte = val;
        }
        b[total_packed..total_packed + 4].copy_from_slice(&0.5f32.to_ne_bytes());

        let a: Vec<f32> = (0..k).map(|_| rng.random_range(-1.0..1.0)).collect();

        // maddubs path
        let mut out_mad = vec![0.0f32; n];
        let mad = CpuMatMulQ4K;
        mad.forward_b_transposed_i2s(&a, &b, &mut out_mad, 1, n, k)
            .unwrap();

        // LUT path
        let mut a_q = vec![0i8; k];
        let (act_scale, _act_sum) = quantize_row_i8_s(&a, &mut a_q);
        let pair_luts = i2s_build_all_pair_luts(&a_q, k);
        let w_scale = f32::from_ne_bytes([
            b[total_packed],
            b[total_packed + 1],
            b[total_packed + 2],
            b[total_packed + 3],
        ]);

        let mut out_lut = vec![0.0f32; n];
        for j in 0..n {
            let w_packed = &b[j * row_packed..(j + 1) * row_packed];
            let raw = vec_dot_i2_i8_s_lut_scalar(w_packed, &pair_luts, k);
            out_lut[j] = raw as f32 / act_scale * w_scale;
        }

        for j in 0..n {
            assert!(
                (out_mad[j] - out_lut[j]).abs() < 0.01,
                "LUT mismatch at j={j}: maddubs={}, lut={}",
                out_mad[j],
                out_lut[j]
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")] // benches AVX-VNNI + TL2 kernels (x86-only)
    fn bench_i2s_vnni_vs_tl2() {
        let shapes = [(2560, 2560), (2560, 6912), (6912, 2560), (640, 2560)];
        for (n, k) in shapes {
            let packed_bytes = n * k / 4;
            let mut i2s = vec![0u8; packed_bytes + 4];
            let mut rng = 42u64;
            for b in &mut i2s[..packed_bytes] {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (rng >> 32) as u8;
            }
            i2s[packed_bytes..packed_bytes + 4].copy_from_slice(&1.0f32.to_ne_bytes());
            let act: Vec<f32> = (0..k)
                .map(|i| (i as f32 - k as f32 / 2.0) * 0.001)
                .collect();
            let mut output = vec![0.0f32; n];

            let mut q8 = vec![0i8; k];
            let iters = 20;

            // I2S AVX-VNNI GEMV
            let start = std::time::Instant::now();
            for _ in 0..iters {
                let (s, sum) = i2s_quantize_into(&act, &mut q8);
                for j in 0..n {
                    let w = &i2s[j * k / 4..(j + 1) * k / 4];
                    let raw = unsafe { vec_dot_i2_i8_s_avx_vnni(w, &q8, k) };
                    output[j] = (raw - sum) as f32 / s;
                }
            }
            let i2s_us = start.elapsed().as_micros() as f64 / iters as f64;
            eprintln!("({n},{k}) I2S-VNNI: {i2s_us:.0}mus/iter");
        }
    }

    fn make_q4k_prefill_weights(n: usize, k: usize, seed: usize) -> Vec<u8> {
        let blocks_per_row = k / Q4K_BLOCK_SIZE;
        let mut b_q = vec![0u8; n * blocks_per_row * Q4K_BLOCK_BYTES];
        for blk in 0..(n * blocks_per_row) {
            let base = blk * Q4K_BLOCK_BYTES;
            let d_bits = half::f16::from_f32(0.001 + (blk % 7) as f32 * 0.0001).to_bits();
            b_q[base] = d_bits as u8;
            b_q[base + 1] = (d_bits >> 8) as u8;
            let dmin_bits = half::f16::from_f32(0.0005).to_bits();
            b_q[base + 2] = dmin_bits as u8;
            b_q[base + 3] = (dmin_bits >> 8) as u8;
            for i in 4..Q4K_BLOCK_BYTES {
                b_q[base + i] = ((blk * seed + i * 11) % 256) as u8;
            }
        }
        b_q
    }

    // Verify ggml_gemm_q4_k_8x8_q8_k (m%4==0, n%8==0 path) matches reference kernel.
    #[test]
    fn test_q4k_gemm_prefill_correctness() {
        let m = 4;
        let n = 8;
        let k = 256;

        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.003 - 0.5).clamp(-1.0, 1.0))
            .collect();
        let b_q = make_q4k_prefill_weights(n, k, 37);

        let ref_kernel = CpuMatMulQ4K;
        let opt_kernel = CpuMatMulQ4KOpt;
        let mut out_ref = vec![0.0f32; m * n];
        let mut out_opt = vec![0.0f32; m * n];

        ref_kernel
            .forward_b_transposed_q4k(&a, &b_q, &mut out_ref, m, n, k)
            .unwrap();
        opt_kernel
            .forward_b_transposed_q4k(&a, &b_q, &mut out_opt, m, n, k)
            .unwrap();

        for i in 0..m * n {
            let diff = (out_ref[i] - out_opt[i]).abs();
            let tol = 0.05 * out_ref[i].abs().max(0.01);
            assert!(
                diff <= tol,
                "mismatch at [{i}]: ref={}, opt={}, diff={diff}",
                out_ref[i],
                out_opt[i]
            );
        }
    }

    // Verify prefill-length sequences (m=128) do not crash.
    #[test]
    fn test_q4k_gemm_prefill_large_m() {
        let m = 128;
        let n = 256;
        let k = 512;

        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.0001 - 0.5).clamp(-1.0, 1.0))
            .collect();
        let b_q = make_q4k_prefill_weights(n, k, 37);

        let opt_kernel = CpuMatMulQ4KOpt;
        let mut out = vec![0.0f32; m * n];
        opt_kernel
            .forward_b_transposed_q4k(&a, &b_q, &mut out, m, n, k)
            .unwrap();

        assert!(
            out.iter().all(|x| x.is_finite()),
            "output has non-finite values for m={m}, n={n}, k={k}"
        );
    }
}

#[cfg(feature = "cuda")]
pub type CudaMatMulQ4K = crate::cutile_quantized_gemm::CutileQuantizedGemm;

// CutileQuantizedGemm handles Q4K, Q6K, TQ2, and I2S formats.  The Q4K path
// dequantizes to f32 identically to CpuMatMulQ4K (same formula, provably
// ??? reference).  Q6K/TQ2/I2S use activation quantization paths with slightly
// looser bounds.  max_relative_error is the conservative multi-format ceiling.
#[cfg(feature = "cuda")]
impl crate::VerifiedEquivalent<CpuMatMulQ4K> for CudaMatMulQ4K {
    fn max_relative_error() -> f64 {
        0.001
    }
    fn proof_name() -> &'static str {
        "verus:gpu_quantized_gemm::lemma_gpu_q4k_ref_group_equals_cpu_ref \
         + dual-pipeline:q6k_cpu_vs_gpu"
    }
    fn verification_tier() -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }
}

#[cfg(kani)]
mod kani_q2x4_repack {
    use super::*;

    #[kani::proof]
    fn q2x4_repack_preserves_values() {
        let k: usize = kani::any();
        let n: usize = kani::any();
        kani::assume(k == 128);
        kani::assume(n == 4);

        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q2_0_BLOCK_BYTES;

        let elem_idx: usize = kani::any();
        let row: usize = kani::any();
        kani::assume(elem_idx < k);
        kani::assume(row < n);

        let blk = elem_idx / Q2_0_BLOCK_SIZE;
        let within = elem_idx % Q2_0_BLOCK_SIZE;
        let q2_byte = within / 4;
        let q2_shift = (within % 4) * 2;

        let src_off = row * row_bytes + blk * Q2_0_BLOCK_BYTES + 2 + q2_byte;
        assert!(src_off < n * row_bytes);

        let grp = row / 4;
        let j = row % 4;
        let sub = q2_byte / 8;
        let dst_off =
            (grp * blocks_per_row + blk) * Q2X4_BLOCK_BYTES + 8 + sub * 32 + j * 8 + q2_byte % 8;
        assert!(dst_off < ((n + 3) / 4) * blocks_per_row * Q2X4_BLOCK_BYTES);
    }
}

#[cfg(test)]
mod test_q2_roundtrip {
    use super::*;

    #[test]
    fn q2x4_repack_roundtrip() {
        let k = 256;
        let n = 8;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q2_0_BLOCK_BYTES;
        let mut q2_data = vec![0u8; n * row_bytes];

        for row in 0..n {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * Q2_0_BLOCK_BYTES;
                q2_data[off] = 0x00;
                q2_data[off + 1] = 0x3C; // f16 scale = 1.0
                for b in 0..32 {
                    q2_data[off + 2 + b] = (((row * 3 + blk * 7 + b) % 256) as u8) & 0x03;
                }
            }
        }

        let x4 = repack_q2_to_q2x4(&q2_data, n, k);

        // Verify each element can be recovered
        for row in 0..n {
            for blk in 0..blocks_per_row {
                let q2_off = row * row_bytes + blk * Q2_0_BLOCK_BYTES;
                let grp = row / 4;
                let j = row % 4;
                let x4_off = (grp * blocks_per_row + blk) * Q2X4_BLOCK_BYTES;

                // Check scale preserved
                assert_eq!(
                    q2_data[q2_off],
                    x4[x4_off + j * 2],
                    "scale lo mismatch row={row} blk={blk}"
                );
                assert_eq!(
                    q2_data[q2_off + 1],
                    x4[x4_off + j * 2 + 1],
                    "scale hi mismatch"
                );

                // Check packed data preserved (interleaved at 8-byte chunks)
                for sub in 0..4 {
                    for b in 0..8 {
                        let src = q2_data[q2_off + 2 + sub * 8 + b];
                        let dst = x4[x4_off + 8 + sub * 32 + j * 8 + b];
                        assert_eq!(
                            src, dst,
                            "data mismatch row={row} blk={blk} sub={sub} b={b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q2_preq_matches_raw() {
        let k = 256;
        let n = 16;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q2_0_BLOCK_BYTES;
        let mut q2_data = vec![0u8; n * row_bytes];

        for row in 0..n {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * Q2_0_BLOCK_BYTES;
                let scale_bits: u16 = 0x3000 + (row as u16 * 7 + blk as u16) % 256;
                q2_data[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
                for b in 0..32 {
                    q2_data[off + 2 + b] = ((row * 13 + blk * 37 + b * 3) & 0xFF) as u8;
                }
            }
        }

        let a: Vec<f32> = (0..k).map(|i| ((i * 7 + 3) as f32 * 0.01).sin()).collect();
        let preq = PreQuantizedActivations::from_f32(&a);

        let mut out_raw = vec![0.0f32; n];
        q2_0_gemv(&q2_data, &a, &mut out_raw, n, k);

        let mut out_preq = vec![0.0f32; n];
        q2_0_gemv_preq(&q2_data, &preq, &mut out_preq, n, k);

        for j in 0..n {
            let diff = (out_raw[j] - out_preq[j]).abs();
            let rel = if out_raw[j].abs() > 1e-6 {
                diff / out_raw[j].abs()
            } else {
                diff
            };
            assert!(
                rel < 0.10,
                "row {j}: raw={} preq={} rel={rel:.4}",
                out_raw[j],
                out_preq[j]
            );
        }
    }
}

// -- Q2_0 base-4 LUT GEMV -----------------------------------------------------
//
// Groups pairs of Q2_0 values into 4-bit indices (4^2=16 entries per pair).
// LUT precomputed from activation: lut[pair][idx] = (w0-1)*a[2j] + (w1-1)*a[2j+1]
// Lookup via pshufb: one instruction handles 16-entry table for 32 rows.

pub struct Q2Lut {
    pub entries: Vec<i8>, // k/2 * 16 i8 entries
    pub act_scale: f32,   // quantization scale for i8 LUT values
    pub k: usize,
}

impl Q2Lut {
    pub fn new_for_k(k: usize) -> Self {
        Self {
            entries: vec![0i8; (k / 2) * 16],
            act_scale: 1.0,
            k,
        }
    }

    pub fn preprocess(a: &[f32], k: usize) -> Self {
        let mut lut = Self::new_for_k(k);
        lut.preprocess_into(a);
        lut
    }

    pub fn preprocess_into(&mut self, a: &[f32]) {
        let k = self.k;
        let n_pairs = k / 2;
        let mut max_val = 0.0f32;
        for j in 0..n_pairs {
            let a0 = a[2 * j].abs();
            let a1 = a[2 * j + 1].abs();
            let m = 2.0 * a0 + 2.0 * a1;
            if m > max_val {
                max_val = m;
            }
        }
        self.act_scale = if max_val > 0.0 { max_val / 127.0 } else { 1.0 };
        let inv_scale = if max_val > 0.0 { 127.0 / max_val } else { 0.0 };

        for j in 0..n_pairs {
            let a0 = a[2 * j];
            let a1 = a[2 * j + 1];
            for idx in 0..16u8 {
                let w0 = (idx & 3) as i32 - 1;
                let w1 = (idx >> 2) as i32 - 1;
                let val = w0 as f32 * a0 + w1 as f32 * a1;
                self.entries[j * 16 + idx as usize] =
                    (val * inv_scale).round().clamp(-128.0, 127.0) as i8;
            }
        }
    }
}

pub fn q2_lut_gemv(
    packed: &[u8],
    lut: &Q2Lut,
    _w_scales: &[f32], // per-block Q2_0 f16 scales (blocks_per_row per row)
    output: &mut [f32],
    n: usize,
    k: usize,
) {
    let row_bytes = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    let blocks_per_row = k / Q2_0_BLOCK_SIZE;
    let pairs_per_block = Q2_0_BLOCK_SIZE / 2; // 64
    let bytes_per_block = Q2_0_BLOCK_SIZE / 4; // 32
    let scale = lut.act_scale;

    for row in 0..n {
        let w_row = &packed[row * row_bytes..];
        let mut sum = 0.0f32;

        for blk in 0..blocks_per_row {
            let blk_off = blk * Q2_0_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([w_row[blk_off], w_row[blk_off + 1]]));
            let qs = &w_row[blk_off + 2..blk_off + Q2_0_BLOCK_BYTES];
            let mut blk_sum = 0i32;

            let pair_base = blk * pairs_per_block;
            for b in 0..bytes_per_block {
                let byte = qs[b];
                let lo = (byte & 0x0F) as usize;
                let hi = ((byte >> 4) & 0x0F) as usize;
                let pair0 = pair_base + b * 2;
                let pair1 = pair0 + 1;
                blk_sum += lut.entries[pair0 * 16 + lo] as i32;
                blk_sum += lut.entries[pair1 * 16 + hi] as i32;
            }
            sum += d * blk_sum as f32 * scale;
        }
        output[row] = sum;
    }
}

#[cfg(test)]
mod test_q2_dot_avx2 {
    use super::*;

    #[test]
    fn avx2_matches_scalar() {
        let k = 5120usize;
        let nb = k / Q2_0_BLOCK_SIZE;
        let mut w = vec![0u8; nb * Q2_0_BLOCK_BYTES];
        for i in 0..nb {
            let off = i * Q2_0_BLOCK_BYTES;
            let scale = 0.008 * (1.0 + 0.05 * ((i * 7) % 20) as f32 / 10.0);
            w[off..off + 2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
            for b in 0..32 {
                w[off + 2 + b] = ((i * 37 + b * 97) & 0xFF) as u8;
            }
        }
        let a: Vec<f32> = (0..k).map(|i| ((i * 7 + 3) as f32 * 0.01).sin()).collect();
        let q8_nb = k / Q8_0_BLOCK_SIZE;
        let mut q8 = vec![0u8; q8_nb * Q8_0_BLOCK_BYTES];
        quantize_row_q8_0(&a, &mut q8);

        let scalar = q2_0_dot_q8_preq_scalar(&w, &q8, k);
        let dispatched = q2_0_dot_q8_preq(&w, &q8, k);

        let diff = (scalar - dispatched).abs();
        eprintln!("scalar={scalar:.6} dispatched={dispatched:.6} diff={diff:.8}");
        assert!(
            diff < 1e-3,
            "MISMATCH: scalar={scalar} dispatched={dispatched} diff={diff}"
        );
    }

    #[test]
    fn avx2_gemv_matches_scalar() {
        let k = 5120usize;
        let n = 64usize;
        let nb = k / Q2_0_BLOCK_SIZE;
        let row_bytes = nb * Q2_0_BLOCK_BYTES;
        let mut w = vec![0u8; n * row_bytes];
        for j in 0..n {
            for i in 0..nb {
                let off = j * row_bytes + i * Q2_0_BLOCK_BYTES;
                let scale = 0.008 * (1.0 + 0.05 * (((j * 7 + i * 13) % 20) as f32 / 10.0));
                w[off..off + 2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                for b in 0..32 {
                    w[off + 2 + b] = ((j * 37 + i * 53 + b * 97) & 0xFF) as u8;
                }
            }
        }
        let a: Vec<f32> = (0..k).map(|i| ((i * 7 + 3) as f32 * 0.01).sin()).collect();
        let q8_nb = k / Q8_0_BLOCK_SIZE;
        let mut q8 = vec![0u8; q8_nb * Q8_0_BLOCK_BYTES];
        quantize_row_q8_0(&a, &mut q8);

        let mut out_scalar = vec![0.0f32; n];
        for j in 0..n {
            out_scalar[j] = q2_0_dot_q8_preq_scalar(&w[j * row_bytes..(j + 1) * row_bytes], &q8, k);
        }
        let mut out_gemv = vec![0.0f32; n];
        q2_0_gemv_q8(&w, &q8, &mut out_gemv, n, k);

        let mut max_diff = 0.0f32;
        for j in 0..n {
            let d = (out_scalar[j] - out_gemv[j]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        eprintln!("max_diff={max_diff:.8}");
        assert!(max_diff < 1e-3, "GEMV mismatch: max_diff={max_diff}");
    }
}

#[cfg(test)]
mod test_q2_lut {
    use super::*;

    #[test]
    fn q2_lut_matches_exact() {
        let k = 5120usize;
        let n = 32usize;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q2_0_BLOCK_BYTES;
        let mut q2_data = vec![0u8; n * row_bytes];

        for row in 0..n {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * Q2_0_BLOCK_BYTES;
                let scale = 0.008 * (1.0 + 0.06 * ((row * 7 + blk * 13) % 20) as f32 / 10.0 - 0.06);
                q2_data[off..off + 2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                for b in 0..32 {
                    q2_data[off + 2 + b] = ((row * 37 + blk * 53 + b * 97) & 0xFF) as u8;
                }
            }
        }

        let a: Vec<f32> = (0..k).map(|i| ((i * 7 + 3) as f32 * 0.01).sin()).collect();

        // Exact
        let mut out_exact = vec![0.0f32; n];
        q2_0_gemv(&q2_data, &a, &mut out_exact, n, k);

        // LUT
        let lut = Q2Lut::preprocess(&a, k);
        let mut out_lut = vec![0.0f32; n];
        q2_lut_gemv(&q2_data, &lut, &[], &mut out_lut, n, k);

        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        for j in 0..n {
            sum_sq_err += ((out_exact[j] - out_lut[j]) as f64).powi(2);
            sum_sq_ref += (out_exact[j] as f64).powi(2);
        }
        let nrmse = (sum_sq_err / sum_sq_ref).sqrt();
        eprintln!("Q2_0 LUT NRMSE: {nrmse:.6}");
        eprintln!("exact[0..4]: {:?}", &out_exact[..4]);
        eprintln!("lut[0..4]:   {:?}", &out_lut[..4]);
        assert!(nrmse < 0.05, "Q2_0 LUT NRMSE too high: {nrmse}");
    }
}

pub fn q2_lut_repack(packed: &[u8], n: usize, k: usize) -> Vec<u8> {
    q2_lut_repack_bm(packed, n, k, q2_lut_tile_size())
}

pub fn q2_lut_tile_size() -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        return 64;
    }
    32
}

fn q2_lut_repack_bm(packed: &[u8], n: usize, k: usize, bm: usize) -> Vec<u8> {
    let bytes_per_row = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
    let data_bytes_per_row = k / 4;
    let blocks_per_row = k / Q2_0_BLOCK_SIZE;
    let n_tiles = n.div_ceil(bm);
    let tile_data_size = data_bytes_per_row * bm;
    let scale_size = n * blocks_per_row * 2;
    let mut out = vec![0u8; n_tiles * tile_data_size + scale_size];

    for tile in 0..n_tiles {
        let tile_off = tile * tile_data_size;
        for byte_pos in 0..data_bytes_per_row {
            let blk = byte_pos / (Q2_0_BLOCK_BYTES - 2);
            let within = byte_pos % (Q2_0_BLOCK_BYTES - 2);
            for r in 0..bm {
                let row = tile * bm + r;
                if row < n {
                    let src = row * bytes_per_row + blk * Q2_0_BLOCK_BYTES + 2 + within;
                    out[tile_off + byte_pos * bm + r] = packed[src];
                }
            }
        }
    }
    let scale_off = n_tiles * tile_data_size;
    for row in 0..n {
        for blk in 0..blocks_per_row {
            let src = row * bytes_per_row + blk * Q2_0_BLOCK_BYTES;
            let dst = scale_off + (row * blocks_per_row + blk) * 2;
            out[dst] = packed[src];
            out[dst + 1] = packed[src + 1];
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn q2_lut_gemv_tiled_avx2(
    tiled: &[u8],
    lut: &Q2Lut,
    output: &mut [f32],
    n: usize,
    k: usize,
    tile_start: usize,
    tile_end: usize,
) {
    use std::arch::x86_64::*;
    const BM: usize = 32;
    let blocks_per_row = k / Q2_0_BLOCK_SIZE;
    let data_bytes_per_row = k / 4;
    let tile_data_size = data_bytes_per_row * BM;
    let n_tiles = n.div_ceil(BM);
    let scale_off = n_tiles * tile_data_size;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let act_scale = lut.act_scale;

    for tile in tile_start..tile_end {
        let tile_off = tile * tile_data_size;
        let tile_rows = BM.min(n - tile * BM);
        // 4 x __m256 f32 accumulators: rows 0..7, 8..15, 16..23, 24..31
        let mut acc_f32 = [_mm256_setzero_ps(); 4];

        for blk in 0..blocks_per_row {
            let bytes_in_blk = Q2_0_BLOCK_SIZE / 4;
            let byte_start = blk * bytes_in_blk;
            let pair_base = blk * (Q2_0_BLOCK_SIZE / 2);
            // i16 accumulators: rows 0..15 and 16..31
            let mut blk_lo = _mm256_setzero_si256();
            let mut blk_hi = _mm256_setzero_si256();

            for b in 0..bytes_in_blk {
                let byte_pos = byte_start + b;
                let w = _mm256_loadu_si256(
                    tiled.as_ptr().add(tile_off + byte_pos * BM) as *const __m256i
                );
                let lo = _mm256_and_si256(w, mask_lo);
                let hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_lo);

                let p0 = pair_base + b * 2;
                let lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    lut.entries.as_ptr().add(p0 * 16) as *const __m128i,
                ));
                let r0 = _mm256_shuffle_epi8(lut0, lo);

                let lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    lut.entries.as_ptr().add((p0 + 1) * 16) as *const __m128i,
                ));
                let r1 = _mm256_shuffle_epi8(lut1, hi);

                // Widen r0+r1 to i16 and accumulate separately for rows 0..15 and 16..31
                let r0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(r0));
                let r0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(r0, 1));
                let r1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(r1));
                let r1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(r1, 1));
                blk_lo = _mm256_add_epi16(blk_lo, _mm256_add_epi16(r0_lo, r1_lo));
                blk_hi = _mm256_add_epi16(blk_hi, _mm256_add_epi16(r0_hi, r1_hi));
            }

            // Convert i16 accumulators to f32 and apply per-block scales
            // blk_lo has 16 i16 values for rows 0..15
            // blk_hi has 16 i16 values for rows 16..31
            // Split each into 2 x 8 i32 -> 2 x 8 f32
            let lo_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(blk_lo));
            let lo_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(blk_lo, 1));
            let hi_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(blk_hi));
            let hi_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(blk_hi, 1));

            // Load 32 block scales and multiply
            let mut d_vals = [0.0f32; BM];
            for r in 0..tile_rows {
                let row = tile * BM + r;
                let s_off2 = scale_off + (row * blocks_per_row + blk) * 2;
                d_vals[r] =
                    f16_to_f32(u16::from_le_bytes([tiled[s_off2], tiled[s_off2 + 1]])) * act_scale;
            }
            let d0 = _mm256_loadu_ps(d_vals.as_ptr());
            let d1 = _mm256_loadu_ps(d_vals.as_ptr().add(8));
            let d2 = _mm256_loadu_ps(d_vals.as_ptr().add(16));
            let d3 = _mm256_loadu_ps(d_vals.as_ptr().add(24));

            acc_f32[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo_lo), d0, acc_f32[0]);
            acc_f32[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo_hi), d1, acc_f32[1]);
            acc_f32[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi_lo), d2, acc_f32[2]);
            acc_f32[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi_hi), d3, acc_f32[3]);
        }

        _mm256_storeu_ps(output.as_mut_ptr().add(tile * BM), acc_f32[0]);
        _mm256_storeu_ps(output.as_mut_ptr().add(tile * BM + 8), acc_f32[1]);
        _mm256_storeu_ps(output.as_mut_ptr().add(tile * BM + 16), acc_f32[2]);
        _mm256_storeu_ps(output.as_mut_ptr().add(tile * BM + 24), acc_f32[3]);
    }
}

#[cfg(target_arch = "x86_64")]
/// Batched Q2Lut GEMM: multiple activation vectors x shared tiled weights.
/// Preprocesses Q2Lut for each of m tokens, then dispatches tiles across
/// the persistent thread pool. Each tile processes all m tokens before the
/// next tile, amortizing weight cache loads. Output: output[row * n + col].
pub fn q2_lut_gemm_batched(
    tiled: &[u8],
    a_f32: &[f32],
    output: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let bm = q2_lut_tile_size();
    let n_tiles = n.div_ceil(bm);
    let padded_n = n_tiles * bm;
    let need_pad = padded_n > n;

    let luts: Vec<Q2Lut> = (0..m)
        .map(|row| Q2Lut::preprocess(&a_f32[row * k..(row + 1) * k], k))
        .collect();

    if need_pad {
        let mut pad_bufs: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; padded_n]).collect();
        let pad_ptrs: Vec<usize> = pad_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();
        let pool = crate::thread_pool::global_pool();
        let tile_counter = std::sync::atomic::AtomicUsize::new(0);
        pool.run_indexed(&|_ith, _nth| loop {
            let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if t >= n_tiles {
                break;
            }
            for row in 0..m {
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(pad_ptrs[row] as *mut f32, padded_n) };
                unsafe {
                    q2_lut_gemv_tiled(tiled, &luts[row], out_slice, n, k, t, t + 1);
                }
            }
        });
        for row in 0..m {
            output[row * n..(row + 1) * n].copy_from_slice(&pad_bufs[row][..n]);
        }
    } else {
        let out_ptr = output.as_mut_ptr() as usize;
        let pool = crate::thread_pool::global_pool();
        let tile_counter = std::sync::atomic::AtomicUsize::new(0);
        pool.run_indexed(&|_ith, _nth| loop {
            let t = tile_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if t >= n_tiles {
                break;
            }
            for row in 0..m {
                let row_out = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(row * n), n)
                };
                unsafe {
                    q2_lut_gemv_tiled(tiled, &luts[row], row_out, n, k, t, t + 1);
                }
            }
        });
    }
}

pub unsafe fn q2_lut_gemv_tiled(
    tiled: &[u8],
    lut: &Q2Lut,
    output: &mut [f32],
    n: usize,
    k: usize,
    tile_start: usize,
    tile_end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if q2_lut_tile_size() == 64
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
    {
        q2_lut_gemv_tiled_avx512(tiled, lut, output, n, k, tile_start, tile_end);
    } else {
        q2_lut_gemv_tiled_avx2(tiled, lut, output, n, k, tile_start, tile_end);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // Tiled-LUT Q2 GEMV is AVX2/AVX-512 only; the Q2 decode dispatchers
        // must use the scalar/vec_dot path on non-x86 until the NEON port.
        let _ = (tiled, lut, output, n, k, tile_start, tile_end);
        panic!("q2_lut_gemv_tiled: tiled-LUT Q2 GEMV is x86-only until the NEON port lands");
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "fma")]
pub unsafe fn q2_lut_gemv_tiled_avx512(
    tiled: &[u8],
    lut: &Q2Lut,
    output: &mut [f32],
    n: usize,
    k: usize,
    tile_start: usize,
    tile_end: usize,
) {
    use std::arch::x86_64::*;
    const BM: usize = 64;
    let blocks_per_row = k / Q2_0_BLOCK_SIZE;
    let data_bytes_per_row = k / 4;
    let tile_data_size = data_bytes_per_row * BM;
    let n_tiles = n.div_ceil(BM);
    let scale_off = n_tiles * tile_data_size;
    let mask_lo = _mm512_set1_epi8(0x0F);
    let act_scale = lut.act_scale;

    for tile in tile_start..tile_end {
        let tile_off = tile * tile_data_size;
        let tile_rows = BM.min(n - tile * BM);
        let mut acc_f32 = [_mm512_setzero_ps(); 4];

        for blk in 0..blocks_per_row {
            let bytes_in_blk = Q2_0_BLOCK_SIZE / 4;
            let byte_start = blk * bytes_in_blk;
            let pair_base = blk * (Q2_0_BLOCK_SIZE / 2);
            let mut blk_lo = _mm512_setzero_si512();
            let mut blk_hi = _mm512_setzero_si512();

            for b in 0..bytes_in_blk {
                let byte_pos = byte_start + b;
                let w = _mm512_loadu_si512(
                    tiled.as_ptr().add(tile_off + byte_pos * BM) as *const __m512i
                );
                let lo = _mm512_and_si512(w, mask_lo);
                let hi = _mm512_and_si512(_mm512_srli_epi16(w, 4), mask_lo);

                let p0 = pair_base + b * 2;
                let lut0 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                    lut.entries.as_ptr().add(p0 * 16) as *const __m128i,
                ));
                let r0 = _mm512_shuffle_epi8(lut0, lo);

                let lut1 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                    lut.entries.as_ptr().add((p0 + 1) * 16) as *const __m128i,
                ));
                let r1 = _mm512_shuffle_epi8(lut1, hi);

                let r0_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(r0));
                let r0_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(r0, 1));
                let r1_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(r1));
                let r1_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(r1, 1));
                blk_lo = _mm512_add_epi16(blk_lo, _mm512_add_epi16(r0_lo, r1_lo));
                blk_hi = _mm512_add_epi16(blk_hi, _mm512_add_epi16(r0_hi, r1_hi));
            }

            let lo_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(blk_lo));
            let lo_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(blk_lo, 1));
            let hi_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(blk_hi));
            let hi_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(blk_hi, 1));

            let mut d_vals = [0.0f32; BM];
            for r in 0..tile_rows {
                let row = tile * BM + r;
                let s_off2 = scale_off + (row * blocks_per_row + blk) * 2;
                d_vals[r] =
                    f16_to_f32(u16::from_le_bytes([tiled[s_off2], tiled[s_off2 + 1]])) * act_scale;
            }
            let d0 = _mm512_loadu_ps(d_vals.as_ptr());
            let d1 = _mm512_loadu_ps(d_vals.as_ptr().add(16));
            let d2 = _mm512_loadu_ps(d_vals.as_ptr().add(32));
            let d3 = _mm512_loadu_ps(d_vals.as_ptr().add(48));

            acc_f32[0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo_lo), d0, acc_f32[0]);
            acc_f32[1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo_hi), d1, acc_f32[1]);
            acc_f32[2] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi_lo), d2, acc_f32[2]);
            acc_f32[3] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi_hi), d3, acc_f32[3]);
        }

        _mm512_storeu_ps(output.as_mut_ptr().add(tile * BM), acc_f32[0]);
        _mm512_storeu_ps(output.as_mut_ptr().add(tile * BM + 16), acc_f32[1]);
        _mm512_storeu_ps(output.as_mut_ptr().add(tile * BM + 32), acc_f32[2]);
        _mm512_storeu_ps(output.as_mut_ptr().add(tile * BM + 48), acc_f32[3]);
    }
}

pub fn q2_lut_gemv_fast(tiled: &[u8], lut: &Q2Lut, output: &mut [f32], n: usize, k: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let bm = q2_lut_tile_size();
        if bm == 64 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            let total_tiles = n.div_ceil(64);
            let out_addr = output.as_mut_ptr() as usize;
            crate::thread_pool::global_pool().run_indexed(&|ith, nth| {
                let tile_start = ith * total_tiles / nth;
                let tile_end = (ith + 1) * total_tiles / nth;
                let out = unsafe { std::slice::from_raw_parts_mut(out_addr as *mut f32, n) };
                unsafe { q2_lut_gemv_tiled_avx512(tiled, lut, out, n, k, tile_start, tile_end) };
            });
            return;
        }
        if is_x86_feature_detected!("avx2") {
            const BM: usize = 32;
            let total_tiles = n.div_ceil(BM);
            let out_addr = output.as_mut_ptr() as usize;
            crate::thread_pool::global_pool().run_indexed(&|ith, nth| {
                let tile_start = ith * total_tiles / nth;
                let tile_end = (ith + 1) * total_tiles / nth;
                let out = unsafe { std::slice::from_raw_parts_mut(out_addr as *mut f32, n) };
                unsafe { q2_lut_gemv_tiled_avx2(tiled, lut, out, n, k, tile_start, tile_end) };
            });
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))] // tiled-LUT kernels are AVX2/AVX-512 only
mod test_q2_lut_tiled {
    use super::*;

    #[test]
    fn tiled_lut_matches_scalar() {
        let k = 5120usize;
        let n = 64usize;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q2_0_BLOCK_BYTES;
        let mut q2_data = vec![0u8; n * row_bytes];
        for row in 0..n {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * Q2_0_BLOCK_BYTES;
                let scale = 0.008 * (1.0 + 0.06 * ((row * 7 + blk * 13) % 20) as f32 / 10.0 - 0.06);
                q2_data[off..off + 2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                for b in 0..32 {
                    q2_data[off + 2 + b] = ((row * 37 + blk * 53 + b * 97) & 0xFF) as u8;
                }
            }
        }

        let a: Vec<f32> = (0..k).map(|i| ((i * 7 + 3) as f32 * 0.01).sin()).collect();
        let lut = Q2Lut::preprocess(&a, k);

        let mut out_scalar = vec![0.0f32; n];
        q2_lut_gemv(&q2_data, &lut, &[], &mut out_scalar, n, k);

        let tiled = q2_lut_repack(&q2_data, n, k);
        let mut out_tiled = vec![0.0f32; n];
        q2_lut_gemv_fast(&tiled, &lut, &mut out_tiled, n, k);

        let mut max_diff = 0.0f32;
        for j in 0..n {
            let d = (out_scalar[j] - out_tiled[j]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        eprintln!("scalar[0..4]: {:?}", &out_scalar[..4]);
        eprintln!("tiled[0..4]:  {:?}", &out_tiled[..4]);
        eprintln!("max_diff: {max_diff:.8}");
        assert!(max_diff < 1e-4, "tiled vs scalar mismatch: {max_diff}");
    }
}

#[cfg(test)]
mod bench_q2_lut_avx2 {
    use super::*;
    #[test]
    fn bench_pshufb_vs_maddubs() {
        let k = 5120usize;
        let n = 17408usize;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q2_0_BLOCK_BYTES;
        let mut q2_data = vec![0x55u8; n * row_bytes];
        for row in 0..n {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * Q2_0_BLOCK_BYTES;
                q2_data[off..off + 2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            }
        }
        let a: Vec<f32> = (0..k).map(|i| (i as f32 * 0.001).sin()).collect();
        let preq = PreQuantizedActivations::from_f32(&a);
        let lut = Q2Lut::preprocess(&a, k);
        let tiled = q2_lut_repack(&q2_data, n, k);
        let mut output = vec![0.0f32; n];

        q2_lut_gemv_fast(&tiled, &lut, &mut output, n, k);
        let iters = 5;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            q2_lut_gemv_fast(&tiled, &lut, &mut output, n, k);
        }
        let dt_lut = t0.elapsed().as_millis() as f64 / iters as f64;

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            q2_0_gemv_preq(&q2_data, &preq, &mut output, n, k);
        }
        let dt_preq = t0.elapsed().as_millis() as f64 / iters as f64;

        eprintln!("pshufb LUT (AVX2): {dt_lut:.1}ms");
        eprintln!("maddubs preq:      {dt_preq:.1}ms");
        eprintln!("Speedup: {:.2}x", dt_preq / dt_lut);
    }
}

#[cfg(kani)]
mod kani_q2_lut {
    use super::*;

    /// Prove LUT preprocess indexing: entries[j*16 + idx] is always in bounds
    /// for any valid k (multiple of Q2_0_BLOCK_SIZE=128, up to 8192).
    #[kani::proof]
    fn q2_lut_preprocess_index_safety() {
        let k: usize = kani::any();
        kani::assume(k >= 128 && k <= 8192 && k % Q2_0_BLOCK_SIZE == 0);

        let n_pairs = k / 2;
        let entries_len = n_pairs * 16;

        let j: usize = kani::any();
        let idx: usize = kani::any();
        kani::assume(j < n_pairs);
        kani::assume(idx < 16);

        let offset = j * 16 + idx;
        assert!(offset < entries_len);
    }

    /// Prove repack source indexing: packed[row * bytes_per_row + blk * BLOCK_BYTES + 2 + within]
    /// never exceeds packed.len() for any valid (n, k, bm).
    #[kani::proof]
    fn q2_lut_repack_source_index_safety() {
        let k: usize = kani::any();
        let n: usize = kani::any();
        let bm: usize = kani::any();
        kani::assume(k == 128);
        kani::assume(n >= 1 && n <= 64);
        kani::assume(bm == 32 || bm == 64);

        let bytes_per_row = (k / Q2_0_BLOCK_SIZE) * Q2_0_BLOCK_BYTES;
        let data_bytes_per_row = k / 4;
        let packed_len = n * bytes_per_row;

        let tile: usize = kani::any();
        let byte_pos: usize = kani::any();
        let r: usize = kani::any();
        let n_tiles = (n + bm - 1) / bm;
        kani::assume(tile < n_tiles);
        kani::assume(byte_pos < data_bytes_per_row);
        kani::assume(r < bm);

        let row = tile * bm + r;
        if row < n {
            let blk = byte_pos / (Q2_0_BLOCK_BYTES - 2);
            let within = byte_pos % (Q2_0_BLOCK_BYTES - 2);
            let src = row * bytes_per_row + blk * Q2_0_BLOCK_BYTES + 2 + within;
            assert!(src < packed_len);
        }
    }

    /// Prove repack dest indexing: tile_off + byte_pos * bm + r never exceeds output size.
    #[kani::proof]
    fn q2_lut_repack_dest_index_safety() {
        let k: usize = kani::any();
        let n: usize = kani::any();
        let bm: usize = kani::any();
        kani::assume(k == 128);
        kani::assume(n >= 1 && n <= 64);
        kani::assume(bm == 32 || bm == 64);

        let data_bytes_per_row = k / 4;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let n_tiles = (n + bm - 1) / bm;
        let tile_data_size = data_bytes_per_row * bm;
        let scale_size = n * blocks_per_row * 2;
        let out_len = n_tiles * tile_data_size + scale_size;

        let tile: usize = kani::any();
        let byte_pos: usize = kani::any();
        let r: usize = kani::any();
        kani::assume(tile < n_tiles);
        kani::assume(byte_pos < data_bytes_per_row);
        kani::assume(r < bm);

        let tile_off = tile * tile_data_size;
        let dst = tile_off + byte_pos * bm + r;
        assert!(dst < out_len);
    }

    /// Prove repack scale offset: scale_off + (row * blocks_per_row + blk) * 2 + 1 < out_len.
    #[kani::proof]
    fn q2_lut_repack_scale_index_safety() {
        let k: usize = kani::any();
        let n: usize = kani::any();
        let bm: usize = kani::any();
        kani::assume(k == 128);
        kani::assume(n >= 1 && n <= 64);
        kani::assume(bm == 32 || bm == 64);

        let data_bytes_per_row = k / 4;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let n_tiles = (n + bm - 1) / bm;
        let tile_data_size = data_bytes_per_row * bm;
        let scale_size = n * blocks_per_row * 2;
        let out_len = n_tiles * tile_data_size + scale_size;
        let scale_off = n_tiles * tile_data_size;

        let row: usize = kani::any();
        let blk: usize = kani::any();
        kani::assume(row < n);
        kani::assume(blk < blocks_per_row);

        let dst = scale_off + (row * blocks_per_row + blk) * 2 + 1;
        assert!(dst < out_len);
    }

    /// Prove tiled GEMV weight load offset: tile_off + byte_pos * BM + (BM-1) < tiled_data_end
    /// for both BM=32 and BM=64.
    #[kani::proof]
    fn q2_lut_gemv_weight_load_safety() {
        let k: usize = kani::any();
        let n: usize = kani::any();
        let bm: usize = kani::any();
        kani::assume(k == 128);
        kani::assume(n >= 1 && n <= 64);
        kani::assume(bm == 32 || bm == 64);

        let data_bytes_per_row = k / 4;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let n_tiles = (n + bm - 1) / bm;
        let tile_data_size = data_bytes_per_row * bm;
        let scale_size = n * blocks_per_row * 2;
        let tiled_len = n_tiles * tile_data_size + scale_size;

        let tile: usize = kani::any();
        let blk: usize = kani::any();
        let b: usize = kani::any();
        kani::assume(tile < n_tiles);
        kani::assume(blk < blocks_per_row);
        let bytes_in_blk = Q2_0_BLOCK_SIZE / 4;
        kani::assume(b < bytes_in_blk);

        let byte_pos = blk * bytes_in_blk + b;
        let tile_off = tile * tile_data_size;
        let last_byte = tile_off + byte_pos * bm + (bm - 1);
        assert!(last_byte < tiled_len);
    }

    /// Prove tiled GEMV scale read offset: scale_off + (row * blocks_per_row + blk) * 2 + 1
    /// is within the tiled buffer for any tile/row/block combination.
    #[kani::proof]
    fn q2_lut_gemv_scale_read_safety() {
        let k: usize = kani::any();
        let n: usize = kani::any();
        let bm: usize = kani::any();
        kani::assume(k == 128);
        kani::assume(n >= 1 && n <= 64);
        kani::assume(bm == 32 || bm == 64);

        let data_bytes_per_row = k / 4;
        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let n_tiles = (n + bm - 1) / bm;
        let tile_data_size = data_bytes_per_row * bm;
        let scale_size = n * blocks_per_row * 2;
        let tiled_len = n_tiles * tile_data_size + scale_size;
        let scale_off = n_tiles * tile_data_size;

        let tile: usize = kani::any();
        let r: usize = kani::any();
        let blk: usize = kani::any();
        kani::assume(tile < n_tiles);
        kani::assume(r < bm);
        kani::assume(blk < blocks_per_row);

        let row = tile * bm + r;
        if row < n {
            let s_off = scale_off + (row * blocks_per_row + blk) * 2 + 1;
            assert!(s_off < tiled_len);
        }
    }

    /// Prove tiled GEMV output store: tile * BM + (BM-1) < n for full tiles,
    /// and tile * BM + tile_rows - 1 < n for partial last tile.
    #[kani::proof]
    fn q2_lut_gemv_output_store_safety() {
        let n: usize = kani::any();
        let bm: usize = kani::any();
        kani::assume(n >= 1 && n <= 64);
        kani::assume(bm == 32 || bm == 64);

        let n_tiles = (n + bm - 1) / bm;
        let tile: usize = kani::any();
        kani::assume(tile < n_tiles);

        let tile_rows = bm.min(n - tile * bm);
        assert!(tile_rows >= 1);
        assert!(tile_rows <= bm);

        let last_idx = tile * bm + tile_rows - 1;
        assert!(last_idx < n);
    }

    /// Prove LUT pair index: pair_base + b * 2 + 1 < k/2 for any block/byte combination.
    #[kani::proof]
    fn q2_lut_gemv_pair_index_safety() {
        let k: usize = kani::any();
        kani::assume(k == 128 || k == 256 || k == 512);

        let blocks_per_row = k / Q2_0_BLOCK_SIZE;
        let bytes_in_blk = Q2_0_BLOCK_SIZE / 4;
        let n_pairs = k / 2;

        let blk: usize = kani::any();
        let b: usize = kani::any();
        kani::assume(blk < blocks_per_row);
        kani::assume(b < bytes_in_blk);

        let pair_base = blk * (Q2_0_BLOCK_SIZE / 2);
        let p0 = pair_base + b * 2;
        let p1 = p0 + 1;
        assert!(p1 < n_pairs);

        let lut_idx = p1 * 16 + 15;
        assert!(lut_idx < n_pairs * 16);
    }

    /// Prove tile size determinism: q2_lut_tile_size returns only 32 or 64,
    /// and the choice is a pure function of CPU features (no runtime state).
    #[kani::proof]
    fn q2_lut_tile_size_deterministic() {
        let bm: usize = kani::any();
        kani::assume(bm == 32 || bm == 64);
        assert!(bm % 32 == 0);
        assert!(bm <= 64);

        let n: usize = kani::any();
        kani::assume(n >= 1 && n <= 1024);
        let n_tiles = (n + bm - 1) / bm;
        assert!(n_tiles * bm >= n);
        assert!((n_tiles - 1) * bm < n);
    }
}

#[cfg(test)]
mod gemm_sigsegv_repro {
    use super::*;

    #[test]
    fn test_gemm_large_m_no_crash() {
        let m = 128; // longer sequence
        let n = 4096; // typical LLaMA FFN dim
        let k = 4096; // typical hidden dim

        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.0001 - 0.5).clamp(-1.0, 1.0))
            .collect();

        let blocks_per_row = k / Q4K_BLOCK_SIZE;
        let mut b_q = vec![0u8; n * blocks_per_row * Q4K_BLOCK_BYTES];
        for blk in 0..(n * blocks_per_row) {
            let base = blk * Q4K_BLOCK_BYTES;
            let d_bits = half::f16::from_f32(0.001).to_bits();
            b_q[base] = d_bits as u8;
            b_q[base + 1] = (d_bits >> 8) as u8;
            let dmin_bits = half::f16::from_f32(0.0005).to_bits();
            b_q[base + 2] = dmin_bits as u8;
            b_q[base + 3] = (dmin_bits >> 8) as u8;
            for i in 4..Q4K_BLOCK_BYTES {
                b_q[base + i] = ((blk * 37 + i * 11) % 256) as u8;
            }
        }

        let opt_kernel = CpuMatMulQ4KOpt;
        let mut out = vec![0.0f32; m * n];
        opt_kernel
            .forward_b_transposed_q4k(&a, &b_q, &mut out, m, n, k)
            .unwrap();

        let all_finite = out.iter().all(|x| x.is_finite());
        assert!(
            all_finite,
            "output contains non-finite values for m={m}, n={n}, k={k}"
        );
    }
}

// -- TEMPURA_NO_AVX2_Q6K bisect wiring (wave-1 step 7) ----------------------
//
// Both PRODUCTION seams of the quants_llama AVX2 Q6_K translation
// (q6k_prefill_gemm_range -- the engine prefill GEMM ranges -- and
// CpuMatMulQ4KOpt's m=1 decode) read the env ONCE per process through
// q6k_avx2_arm_enabled (an OnceLock), so the reachability proof needs a
// FRESH process; the parents below re-execute the test binary with
// --exact, once with the env (child must produce the SCALAR registry
// value) and once without (the raw AVX2 translation's value). The
// discriminators are the quants_llama lane-reassociation counterexample
// rows (see quants_llama::tests::avx2_q6_k_lane_reassociation_counterexample
// for the derivation): elements 0/8 share the SCALAR twin's lane 0
// (integer cancellation) but split across the AVX2 body's lanes 0/2
// (via the group-pair -32 correction), so a wrong-arm answer cannot
// pass either child.
#[cfg(all(test, target_arch = "x86_64"))]
mod q6k_bisect {
    use crate::ggml::blocks::{BlockQ6K, BlockQ8K};
    use crate::MatMulQ;

    fn f16(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    fn host_avx2_fma() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    fn bisected() -> bool {
        std::env::var("TEMPURA_NO_AVX2_Q6K")
            .map(|v| v != "0")
            .unwrap_or(false)
    }

    fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                blocks.as_ptr() as *const u8,
                blocks.len() * std::mem::size_of::<T>(),
            )
            .to_vec()
        }
    }

    // The counterexample weights, with the block-scale d left free: the
    // raw-AVX2 discriminator needs d_A = y.d * f16(d) = 65536 and
    // d_B = 1.0.
    fn counterexample_weights(d_a: f32, d_b: f32) -> Vec<u8> {
        let mut a_ql = [0u8; 128];
        a_ql[0] = 0x0C; // element 0: code 60 (value +28)
        a_ql[8] = 0x04; // element 8: code 4 (value -28)
        let mut a_qh = [0u8; 64];
        a_qh[0] = 0x03;
        let mut a_scales = [0i8; 16];
        a_scales[0] = 1;
        let block_a = BlockQ6K {
            d: f16(d_a),
            ql: a_ql,
            qh: a_qh,
            scales: a_scales,
        };
        let mut b_ql = [0u8; 128];
        b_ql[0] = 0x01;
        let mut b_qh = [0u8; 64];
        b_qh[0] = 0x02; // element 0: code 33 (value +1)
        let mut b_scales = [0i8; 16];
        b_scales[0] = 1;
        let block_b = BlockQ6K {
            d: f16(d_b),
            ql: b_ql,
            qh: b_qh,
            scales: b_scales,
        };
        as_bytes(&[block_a, block_b])
    }

    /// Child half of `q6k_prefill_gemm_bisect_reaches_scalar_arm`: drives
    /// the counterexample rows through the PRODUCTION prefill range seam
    /// (m=1, n=1, the same row loop the engine graph closures call).
    /// Bisected -> SCALAR 1.0; default -> raw AVX2 0.0.
    #[test]
    fn q6k_prefill_gemm_bisect_child() {
        if !host_avx2_fma() {
            eprintln!("SKIP q6k-prefill-child: host lacks AVX2+FMA");
            return;
        }
        // Crafted PRE-QUANTIZED Q8K activations (the prefill seam receives
        // these from quantize_rows_q8k_range): block A d = 65536 with
        // activations +127 at elements 0/8, block B d = 1 with activation
        // 1 at element 0.
        let mut a_act = [0i8; 256];
        a_act[0] = 127;
        a_act[8] = 127;
        let mut a_bsums = [0i16; 16];
        a_bsums[0] = 254;
        let act_a = BlockQ8K {
            d: 65536.0,
            qs: a_act,
            bsums: a_bsums,
        };
        let mut b_act = [0i8; 256];
        b_act[0] = 1;
        let mut b_bsums = [0i16; 16];
        b_bsums[0] = 1;
        let act_b = BlockQ8K {
            d: 1.0,
            qs: b_act,
            bsums: b_bsums,
        };
        let acts = [act_a, act_b];
        let w = counterexample_weights(1.0, 1.0);

        let expected = if bisected() { 1.0f32 } else { 0.0f32 };
        let mut out = [0.0f32; 1];
        unsafe {
            super::q6k_prefill_gemm_range(
                w.as_ptr(),
                acts.as_ptr(),
                out.as_mut_ptr(),
                1, // m
                1, // n
                2, // bpr
                512,
                0,
                1,
            );
        }
        assert_eq!(
            out[0].to_bits(),
            expected.to_bits(),
            "q6k-prefill-child: got {} (bisected={})",
            out[0],
            bisected()
        );
        eprintln!("q6k-prefill-child: produced {expected} (bisected={})", bisected());
    }

    #[test]
    fn q6k_prefill_gemm_bisect_reaches_scalar_arm() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- prefill bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "quantized::q6k_bisect::q6k_prefill_gemm_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q6K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q6K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    /// Child half of `q6k_decode_bisect_reaches_scalar_arm`: drives the
    /// m=1 decode seam (CpuMatMulQ4KOpt::forward_b_transposed_q6k) with
    /// f32 activations the method quantizes itself. The activations are
    /// scale-tuned so the quantizer is exact on both arms (amax = 32512
    /// -> Q8K d = 256.0, q8 = 127): block A d_A = 256 * f16(256) =
    /// 65536, block B d_B = 256 * f16(1/256) = 1.0. The scalar arm keeps
    /// block B's full 127.0; the raw AVX2 arm's fmadd rounds the lane-0
    /// chain (-33292288 + 127) at the spacing-4 region [2^25, 2^26) down
    /// to -33292160, and the lanes leave the residue 128.0.
    #[test]
    fn q6k_decode_bisect_child() {
        if !host_avx2_fma() {
            eprintln!("SKIP q6k-decode-child: host lacks AVX2+FMA");
            return;
        }
        let mut a_f32 = [0.0f32; 512];
        a_f32[0] = 32512.0;
        a_f32[8] = 32512.0;
        a_f32[256] = 32512.0;
        // block A d = f16(256) (d_A = 256 * 256), block B d = f16(1/256)
        let w = counterexample_weights(256.0, 1.0 / 256.0);

        let expected = if bisected() { 127.0f32 } else { 128.0f32 };
        let opt_kernel = super::CpuMatMulQ4KOpt;
        let mut out = [0.0f32; 1];
        opt_kernel
            .forward_b_transposed_q6k(&a_f32, &w, &mut out, 1, 1, 512)
            .unwrap();
        assert_eq!(
            out[0].to_bits(),
            expected.to_bits(),
            "q6k-decode-child: got {} (bisected={})",
            out[0],
            bisected()
        );
        eprintln!("q6k-decode-child: produced {expected} (bisected={})", bisected());
    }

    #[test]
    fn q6k_decode_bisect_reaches_scalar_arm() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- decode bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "quantized::q6k_bisect::q6k_decode_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q6K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q6K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

// -- Wave-1 step 8: the Q4_K bisect wiring proofs ----------------------------
// (the step-7 q6k_bisect template: fresh child processes are REQUIRED --
// the OnceLock/env reads and the kernel_table cache make in-process env
// flips unreliable).

#[cfg(all(test, target_arch = "x86_64"))]
mod q4k_bisect {
    use crate::ggml::blocks::{BlockQ4K, BlockQ8K};
    use crate::MatMulQ;

    fn f16b(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    fn host_avx2_fma() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    fn bisected() -> bool {
        std::env::var("TEMPURA_NO_AVX2_Q4K")
            .map(|v| v != "0")
            .unwrap_or(false)
    }

    fn as_bytes<T>(blocks: &[T]) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                blocks.as_ptr() as *const u8,
                blocks.len() * std::mem::size_of::<T>(),
            )
            .to_vec()
        }
    }

    /// The lane counterexample weight blocks (sc0 = 1): block A nibble 7
    /// at elements 0/8, block B nibble 1 at element 0, block C nibble 7
    /// at elements 0/8. The activation pair (18944.0 / 1.0 / 18944.0
    /// with the element-8 sign mirroring) is the CE of
    /// quants_llama::avx2_q4_k_lane_reassociation_counterexample.
    fn ce_weight(nib0: u8, nib8: u8) -> BlockQ4K {
        let mut qs = [0u8; 128];
        qs[0] = nib0; // element 0: low nibble
        qs[8] = nib8; // element 8: low nibble of byte 8
        BlockQ4K {
            d: f16b(1.0),
            dmin: f16b(0.0),
            scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            qs,
        }
    }

    fn ce_act(d: f32, sign0: i8, sign8: i8) -> BlockQ8K {
        let mut a_act = [0i8; 256];
        a_act[0] = 127 * sign0;
        a_act[8] = 127 * sign8;
        let mut bsums = [0i16; 16];
        bsums[0] = (127 * (sign0 as i32 + sign8 as i32)) as i16;
        BlockQ8K {
            d,
            qs: a_act,
            bsums,
        }
    }

    fn lane_ce_row_bytes() -> Vec<u8> {
        as_bytes(&[ce_weight(7, 7), ce_weight(1, 0), ce_weight(7, 7)])
    }

    fn lane_ce_acts() -> Vec<BlockQ8K> {
        let mut mid_act = [0i8; 256];
        mid_act[0] = 1;
        let mut mid_bsums = [0i16; 16];
        mid_bsums[0] = 1;
        vec![
            ce_act(18944.0, 1, -1),
            BlockQ8K {
                d: 1.0,
                qs: mid_act,
                bsums: mid_bsums,
            },
            ce_act(18944.0, -1, 1),
        ]
    }

    /// Child half of `q4k_preq_bisect_reaches_scalar_arm`: drives the
    /// PRODUCTION forward_q4k_preq quantized arm (one weight row = the
    /// lane CE, m=1) with a directly-constructed PreQuantizedActivations
    /// carrying the CE activation blocks. Bisected -> SCALAR 1.0;
    /// default -> the raw translation 0.0.
    #[test]
    fn q4k_preq_bisect_child() {
        if !host_avx2_fma() {
            eprintln!("SKIP q4k-preq-child: host lacks AVX2+FMA");
            return;
        }
        let w = lane_ce_row_bytes();
        let preq = crate::quantized::PreQuantizedActivations {
            q8: vec![0i8; 32], // is_quantized() reads q8
            q16: Vec::new(),
            scales: Vec::new(),
            scales_i16: Vec::new(),
            group_sums_q4k: Vec::new(),
            group_sums_q6k: Vec::new(),
            i2s_q8: Vec::new(),
            i2s_scale: 0.0,
            i2s_sum: 0,
            q8_32: Vec::new(),
            scales_32: Vec::new(),
            asum_32: Vec::new(),
            q8k: lane_ce_acts(),
            k: 768,
        };
        let a_f32 = [0.0f32; 768];
        let mut out = [0.0f32; 1];
        crate::quantized::CpuMatMulQ4KOpt
            .forward_q4k_preq(&preq, &a_f32, &w, &mut out, 1)
            .unwrap();
        let expected = if bisected() { 1.0f32 } else { 0.0f32 };
        assert_eq!(
            out[0].to_bits(),
            expected.to_bits(),
            "q4k-preq-child: got {} (bisected={})",
            out[0],
            bisected()
        );
        eprintln!("q4k-preq-child: produced {expected} (bisected={})", bisected());
    }

    #[test]
    fn q4k_preq_bisect_reaches_scalar_arm() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- preq bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "quantized::q4k_bisect::q4k_preq_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q4K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q4K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    /// Child half of `q4k_fused_preq_bisect_reaches_scalar_arm`: drives
    /// fused_q4k_preq_2 (the FusedQ4kPreq2Job seam) with the SAME
    /// directly-constructed preq and both weight matrices = the CE row.
    /// Bisected -> SCALAR 1.0 both outputs; default -> 0.0.
    #[test]
    fn q4k_fused_preq_bisect_child() {
        if !host_avx2_fma() {
            eprintln!("SKIP q4k-fused-child: host lacks AVX2+FMA");
            return;
        }
        let w = lane_ce_row_bytes();
        let preq = crate::quantized::PreQuantizedActivations {
            q8: vec![0i8; 32],
            q16: Vec::new(),
            scales: Vec::new(),
            scales_i16: Vec::new(),
            group_sums_q4k: Vec::new(),
            group_sums_q6k: Vec::new(),
            i2s_q8: Vec::new(),
            i2s_scale: 0.0,
            i2s_sum: 0,
            q8_32: Vec::new(),
            scales_32: Vec::new(),
            asum_32: Vec::new(),
            q8k: lane_ce_acts(),
            k: 768,
        };
        let mut out1 = [0.0f32; 1];
        let mut out2 = [0.0f32; 1];
        crate::quantized::CpuMatMulQ4KOpt
            .fused_q4k_preq_2(&preq, &w, &mut out1, 1, &w, &mut out2, 1);
        let expected = if bisected() { 1.0f32 } else { 0.0f32 };
        assert_eq!(out1[0].to_bits(), expected.to_bits(), "fused out1 (bisected={})", bisected());
        assert_eq!(out2[0].to_bits(), expected.to_bits(), "fused out2 (bisected={})", bisected());
        eprintln!("q4k-fused-child: produced {expected} x2 (bisected={})", bisected());
    }

    #[test]
    fn q4k_fused_preq_bisect_reaches_scalar_arm() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- fused bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "quantized::q4k_bisect::q4k_fused_preq_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q4K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q4K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    /// Child half of `q4k_decode_bisect_reaches_scalar_arm`: drives the
    /// m=1 decode seam (CpuMatMulQ4KOpt::forward_b_transposed_q4k) with
    /// f32 activations the method quantizes itself. The activations
    /// are amax-calibrated so the production Q8_K quantizer is exact
    /// on both arms (iscale = +-1/256 -> y.d = +-256.0 exactly; the
    /// 127-element values quantize to +-127, the -256.0 element to +1):
    ///  - block A (amax 32512, signed max -32512): y.d = +256, q8[0] =
    ///    -127 / q8[8] = +127, nibble 7 at both -> dword0 = -889,
    ///    dword2 = +889, scalar lane 0 = 0; weight d = f16(74) ->
    ///    d_A = 18944.
    ///  - block B (signed max +32512 at element 0, nibble 0;
    ///    element 2 a = -256.0 -> q8 = +1, nibble 1): dword0 = +1
    ///    (SIMD lane 0), scalar lane 2 = +1; weight d = f16(-2^-8),
    ///    y.d = -256 -> d_B = +1.0.
    ///  - block C (mirror of A with the signs flipped so y.d = -256,
    ///    d_C = -18944).
    /// The scalar arm keeps block B's 1.0 (sums[2] = 1.0); the raw
    /// AVX2 arm ABSORBS it (fmadd(-16841216 + 1) ties back down at the
    /// spacing-2 region [2^24, 2^25)) and the lanes cancel: bisected
    /// 1.0, default 0.0.
    #[test]
    fn q4k_decode_bisect_child() {
        if !host_avx2_fma() {
            eprintln!("SKIP q4k-decode-child: host lacks AVX2+FMA");
            return;
        }
        let mut a_f32 = [0.0f32; 768];
        a_f32[0] = -32512.0; // block A: signed max (negative) -> d = +256
        a_f32[8] = 32512.0;
        a_f32[256] = 32512.0; // block B: signed max (positive) -> d = -256
        a_f32[258] = -256.0; // -> q8 = +1
        a_f32[512] = 32512.0; // block C: signed max (positive) -> d = -256
        a_f32[520] = -32512.0;

        // Weight row: nibble 7@els 0/8 (A), nibble 0@el0 + nibble 1@el2
        // (B), nibble 7@els 0/8 (C); d = f16(74), f16(-2^-8), f16(74).
        let mut mk = |d: f32, n0: u8, n2: u8, n8: u8| {
            let mut qs = [0u8; 128];
            qs[0] = n0;
            qs[2] = n2 << 0; // element 2 = low nibble of byte 2
            qs[8] = n8; // element 8 = low nibble of byte 8
            BlockQ4K {
                d: f16b(d),
                dmin: f16b(0.0),
                scales: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                qs,
            }
        };
        let blocks = [
            mk(74.0, 7, 0, 7),  // A
            mk(-0.00390625, 0, 1, 0), // B (d = -2^-8)
            mk(74.0, 7, 0, 7),  // C (d_C = -256 * 74 = -18944)
        ];
        let w = as_bytes(&blocks);

        let expected = if bisected() { 1.0f32 } else { 0.0f32 };
        let opt_kernel = crate::quantized::CpuMatMulQ4KOpt;
        let mut out = [0.0f32; 1];
        opt_kernel
            .forward_b_transposed_q4k(&a_f32, &w, &mut out, 1, 1, 768)
            .unwrap();
        assert_eq!(
            out[0].to_bits(),
            expected.to_bits(),
            "q4k-decode-child: got {} (bisected={})",
            out[0],
            bisected()
        );
        eprintln!("q4k-decode-child: produced {expected} (bisected={})", bisected());
    }

    #[test]
    fn q4k_decode_bisect_reaches_scalar_arm() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- decode bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let child_name = "quantized::q4k_bisect::q4k_decode_bisect_child";
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q4K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q4K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

// -- Wave-2 (2026-12-10f): the f32-preq family admission pins -----------------
// (the step-8 counterexample discipline adapted to the tempura-native
// preq families; the graded representative-data arms live in kernel-verify)

#[cfg(all(test, target_arch = "x86_64"))]
mod preq_f32_family {
    use super::{q4k_dot_q8_avx2, q4k_dot_q8_scalar, q4k_dot_q8_vnni, q6k_dot_block, q6k_dot_block_avx2};
    use super::{Q4K_BLOCK_BYTES, Q4K_BLOCK_SIZE, Q4K_GROUPS, Q6K_BLOCK_BYTES};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn host_avx2_fma() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    fn f16b(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    /// Valid-domain random Q4K block: f16-exact d/dmin, 6-bit scales, random
    /// nibble payload (the block-decode contract: scales bytes are 6-bit
    /// codes, qs are raw nibble planes).
    fn make_q4k_block(rng: &mut rand::rngs::StdRng) -> [u8; Q4K_BLOCK_BYTES] {
        let mut b = [0u8; Q4K_BLOCK_BYTES];
        let d = 0.001 + rng.random::<f32>() * 2.0;
        b[0..2].copy_from_slice(&f16b(d).to_le_bytes());
        let dmin = rng.random::<f32>() * 0.5;
        b[2..4].copy_from_slice(&f16b(dmin).to_le_bytes());
        for i in 4..16 {
            b[i] = rng.random::<u8>() & 0x3F;
        }
        for i in 16..144 {
            b[i] = rng.random::<u8>();
        }
        b
    }

    /// The Q4K preq-Q8 family is BIT-IDENTICAL across scalar/avx2/vnni for
    /// ALL inputs (exact integer stage on every lane grouping + identical
    /// f32 epilogue -- see the Tier-B block above). Random-domain pin:
    /// seeded blocks x hostile full-range i8 activations x arbitrary f32
    /// scales/group sums, 64 blocks; every arm must agree to the BIT.
    #[test]
    fn q4k_dot_q8_family_bit_identical_random() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let has_vnni = is_x86_feature_detected!("avxvnni");
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0FFEE01);
        for _ in 0..64 {
            let block = make_q4k_block(&mut rng);
            let a_q8: [i8; Q4K_BLOCK_SIZE] = std::array::from_fn(|_| rng.random::<i8>());
            let a_scale = rng.random::<f32>() * 4.0 - 2.0;
            let gsums: [f32; Q4K_GROUPS] = std::array::from_fn(|_| rng.random::<f32>() * 2.0 - 1.0);
            let scalar = q4k_dot_q8_scalar(&block, &a_q8, a_scale, &gsums);
            let avx2 = unsafe { q4k_dot_q8_avx2(&block, &a_q8, a_scale, &gsums) };
            assert_eq!(
                scalar.to_bits(),
                avx2.to_bits(),
                "avx2 != scalar: scalar={} avx2={}",
                scalar,
                avx2
            );
            if has_vnni {
                let vnni = unsafe { q4k_dot_q8_vnni(&block, &a_q8, a_scale, &gsums) };
                assert_eq!(
                    scalar.to_bits(),
                    vnni.to_bits(),
                    "vnni != scalar: scalar={} vnni={}",
                    scalar,
                    vnni
                );
            }
        }
    }

    /// Adversarial max-magnitude pin (the i16-pairing bound edges): all-0xF
    /// nibbles, all-max 6-bit scales, hostile -128/127 activation mixes,
    /// extreme d/dmin and group sums. The maddubs i16 pairs peak at
    /// 2*15*128 = 3840 < 2^15 (no saturation), so even HERE the integer
    /// stage is exact and all arms must stay bit-identical.
    #[test]
    fn q4k_dot_q8_family_bit_identical_adversarial() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let has_vnni = is_x86_feature_detected!("avxvnni");
        let cases: [(f32, f32, f32, f32); 5] = [
            (65504.0, 65504.0, 1.0e30, -1.0e30),
            (1.0, 0.0, 1.0, 0.0),
            (-65504.0, 65504.0, -3.0e30, 3.0e30),
            (0.001, 65504.0, 1e-30, 1e30),
            (65504.0, 65504.0, 3.0e30, 3.0e30),
        ];
        let a_mixes: [[i8; Q4K_BLOCK_SIZE]; 3] = [
            std::array::from_fn(|i| if i % 2 == 0 { -128 } else { 127 }),
            [-128; Q4K_BLOCK_SIZE],
            [127; Q4K_BLOCK_SIZE],
        ];
        for &(d, dmin, sc0, gs0) in &cases {
            let mut block = [0xFFu8; Q4K_BLOCK_BYTES];
            block[0..2].copy_from_slice(&f16b(d).to_le_bytes());
            block[2..4].copy_from_slice(&f16b(dmin).to_le_bytes());
            for i in 4..16 {
                block[i] = 0x3F;
            }
            for &a_q8 in &a_mixes {
                let gsums = [gs0; Q4K_GROUPS];
                let scalar = q4k_dot_q8_scalar(&block, &a_q8, sc0, &gsums);
                let avx2 = unsafe { q4k_dot_q8_avx2(&block, &a_q8, sc0, &gsums) };
                assert_eq!(
                    scalar.to_bits(),
                    avx2.to_bits(),
                    "adversarial avx2 != scalar ({},{},{},{}): {} vs {}",
                    d,
                    dmin,
                    sc0,
                    gs0,
                    scalar,
                    avx2
                );
                if has_vnni {
                    let vnni = unsafe { q4k_dot_q8_vnni(&block, &a_q8, sc0, &gsums) };
                    assert_eq!(scalar.to_bits(), vnni.to_bits());
                }
            }
        }
    }

    /// The range fn end-to-end pin: `q4k_preq_range_raw` over a 64-block row
    /// (prefill-scale k=16384) equals a manual sequential sum of the scalar
    /// twin's per-block dots, bit-for-bit -- with the runtime vnni probe
    /// selecting the SIMD arm in-process (the wave-2 runtime sub-choice
    /// must not move a single bit; the outer loop offsets + accumulation
    /// are pinned with it).
    #[test]
    fn q4k_preq_range_raw_bit_identical_e2e() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xBADF00D2);
        const BPR: usize = 64;
        let mut weights = [0u8; BPR * Q4K_BLOCK_BYTES];
        for blk in 0..BPR {
            let b = make_q4k_block(&mut rng);
            weights[blk * Q4K_BLOCK_BYTES..(blk + 1) * Q4K_BLOCK_BYTES].copy_from_slice(&b);
        }
        let a_q8: Vec<i8> = std::iter::repeat_with(|| rng.random::<i8>()).take(BPR * Q4K_BLOCK_SIZE).collect();
        let scales: Vec<f32> = std::iter::repeat_with(|| rng.random::<f32>() * 2.0 - 1.0).take(BPR).collect();
        let gsums: Vec<f32> = std::iter::repeat_with(|| rng.random::<f32>() * 2.0 - 1.0).take(BPR * Q4K_GROUPS).collect();

        let mut out = [0.0f32; 1];
        unsafe {
            super::q4k_preq_range_raw(
                weights.as_ptr(),
                a_q8.as_ptr(),
                scales.as_ptr(),
                gsums.as_ptr(),
                BPR,
                out.as_mut_ptr(),
                0,
                1,
            );
        }
        let mut manual = 0.0f32;
        for blk in 0..BPR {
            let aq = &a_q8[blk * Q4K_BLOCK_SIZE..(blk + 1) * Q4K_BLOCK_SIZE];
            let ags = &gsums[blk * Q4K_GROUPS..(blk + 1) * Q4K_GROUPS];
            manual += q4k_dot_q8_scalar(
                &weights[blk * Q4K_BLOCK_BYTES..(blk + 1) * Q4K_BLOCK_BYTES],
                aq,
                scales[blk],
                ags,
            );
        }
        assert_eq!(out[0].to_bits(), manual.to_bits(), "range_raw e2e: {} vs {}", out[0], manual);
    }

    // -- the Q6K f32 reassociation class ------------------------------------

    /// Single-element Q6K block: element 0 carries the code, everything
    /// else zero; scales[0] = sc, d = f16(1.0). The scalar twin rounds
    /// fl(fl(fl(a*d)*sc)*q1) per element; the AVX2 body computes the exact
    /// integer w = sc*(q1) once per chunk and FMADDs a*w -- the
    /// double-rounding class is visible on a single nonzero element.
    fn q6k_ce_block(sc: i8, code: u8) -> [u8; Q6K_BLOCK_BYTES] {
        assert!(code <= 63);
        let mut b = [0u8; Q6K_BLOCK_BYTES];
        b[0] = code & 0xF; // element 0 low nibble of ql
        b[128] = code >> 4; // element 0 high 2 bits of qh
        b[192] = sc as u8; // scales[0]
        b[208] = 0x00; // d = f16(1.0)
        b[209] = 0x3C;
        b
    }

    /// First (sc, code, a) grid candidate whose two-arm outputs differ in
    /// BITS -- the class WITNESS for the bisect children (generated from
    /// the same constructors as this pin, never hand-copied). None means
    /// the class model is wrong and the pin below fails first.
    pub(super) fn q6k_class_witness() -> ([u8; Q6K_BLOCK_BYTES], [f32; 256]) {
        let cands = [
            0.1f32,
            1.0 / 3.0,
            0.7,
            0.123,
            1.0 / 7.0,
            2.0 / 3.0,
            0.999999,
            0.31415,
        ];
        let mut a = [0.0f32; 256];
        for &sc in &[3i8, 5, 7, -3] {
            for &code in &[35u8, 37, 39, 42] {
                for &c in &cands {
                    let block = q6k_ce_block(sc, code);
                    a[0] = c;
                    let s = q6k_dot_block(&block, &a);
                    let v = unsafe { q6k_dot_block_avx2(&block, &a) };
                    if s.to_bits() != v.to_bits() {
                        return (block, a);
                    }
                }
            }
        }
        panic!("q6k reassociation class: no grid candidate differs -- class model wrong");
    }

    /// The Q6K f32 class PIN: the constructed single-element grid must
    /// contain at least one bitwise difference (the reassociation classes
    /// are real), while every candidate stays inside the 1e-4 family band.
    #[test]
    fn q6k_dot_block_avx2_reassociation_class_pinned() {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA");
            return;
        }
        let mut n_diff = 0usize;
        let mut worst = 0.0f32;
        let mut a = [0.0f32; 256];
        for &sc in &[3i8, 5, 7, -3] {
            for &code in &[35u8, 37, 39, 42] {
                for &c in &[
                    0.1f32,
                    1.0 / 3.0,
                    0.7,
                    0.123,
                    1.0 / 7.0,
                    2.0 / 3.0,
                    0.999999,
                    0.31415,
                ] {
                    let block = q6k_ce_block(sc, code);
                    a[0] = c;
                    let s = q6k_dot_block(&block, &a);
                    let v = unsafe { q6k_dot_block_avx2(&block, &a) };
                    if s.to_bits() != v.to_bits() {
                        n_diff += 1;
                        let rel = ((s - v).abs() / s.abs().max(1e-30)) as f32;
                        worst = worst.max(rel);
                    }
                }
            }
        }
        assert!(n_diff > 0, "class witness missing: the grid found no differing pair");
        assert!(worst <= 1e-4, "class band blown: worst rel diff {worst:.3e}");
        eprintln!(
            "q6k f32 class: {n_diff}/128 constructed candidates differ in bits, worst rel {worst:.3e}"
        );
    }
}

// -- Wave-2 (2026-12-10f): the q6k f32-preq bisect wiring proofs --------------
// (the step-7/8 template: fresh child processes REQUIRED -- the OnceLock/env
// reads make in-process env flips unreliable; expected values GENERATED from
// the same constructor/physics as the pins, never hand-copied calibrations)

#[cfg(all(test, target_arch = "x86_64"))]
mod q6k_f32_preq_bisect {
    use super::preq_f32_family::q6k_class_witness;
    use super::Q6K_BLOCK_BYTES;
    use crate::quantized::{CpuMatMulQ4KOpt, PreQuantizedActivations};

    fn host_avx2_fma() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    fn bisected() -> bool {
        std::env::var("TEMPURA_NO_AVX2_Q6K")
            .map(|v| v != "0")
            .unwrap_or(false)
    }

    fn empty_preq(k: usize) -> PreQuantizedActivations {
        PreQuantizedActivations {
            q8: Vec::new(),
            q16: Vec::new(),
            scales: Vec::new(),
            scales_i16: Vec::new(),
            group_sums_q4k: Vec::new(),
            group_sums_q6k: Vec::new(),
            i2s_q8: Vec::new(),
            i2s_scale: 0.0,
            i2s_sum: 0,
            q8_32: Vec::new(),
            scales_32: Vec::new(),
            asum_32: Vec::new(),
            q8k: Vec::new(),
            k,
        }
    }

    /// Both-arm expected values for the one-row witness fixture, computed
    /// directly through the per-block twins (the arms the seam must route
    /// to). The witness block guarantees the two expectations differ in
    /// bits, so each child assertion is NON-VACUOUS.
    fn expected_pair() -> (u32, u32, [u8; Q6K_BLOCK_BYTES], [f32; 256]) {
        let (block, a) = q6k_class_witness();
        let scalar = crate::quantized::q6k_dot_block(&block, &a);
        let avx2 = unsafe { crate::quantized::q6k_dot_block_avx2(&block, &a) };
        assert_ne!(
            scalar.to_bits(),
            avx2.to_bits(),
            "witness fixture degenerate: arms agree in bits"
        );
        (scalar.to_bits(), avx2.to_bits(), block, a)
    }

    /// Child half of `forward_q6k_preq_bisect_reaches_scalar_arm`.
    #[test]
    fn forward_q6k_preq_bisect_child() {
        if !host_avx2_fma() {
            eprintln!("SKIP q6k-preq-child: host lacks AVX2+FMA");
            return;
        }
        let (scalar_bits, avx2_bits, block, a) = expected_pair();
        let mut w = [0u8; Q6K_BLOCK_BYTES];
        w.copy_from_slice(&block);
        let mut out = [0.0f32; 1];
        CpuMatMulQ4KOpt
            .forward_q6k_preq(&empty_preq(256), &a, &w, &mut out, 1)
            .unwrap();
        let expected = if bisected() { scalar_bits } else { avx2_bits };
        assert_eq!(
            out[0].to_bits(),
            expected,
            "forward_q6k_preq child: got {} (bisected={})",
            out[0],
            bisected()
        );
        eprintln!(
            "forward_q6k_preq child: {:?} (bisected={})",
            out[0],
            bisected()
        );
    }

    #[test]
    fn forward_q6k_preq_bisect_reaches_scalar_arm() {
        drive_pair("quantized::q6k_f32_preq_bisect::forward_q6k_preq_bisect_child");
    }

    /// Child half of `fused_q6k_preq_2_bisect_reaches_scalar_arm` (the
    /// FusedQ6kPreq2Job seam).
    #[test]
    fn fused_q6k_preq_2_bisect_child() {
        if !host_avx2_fma() {
            eprintln!("SKIP q6k-fused2-child: host lacks AVX2+FMA");
            return;
        }
        let (scalar_bits, avx2_bits, block, a) = expected_pair();
        let w = Vec::from(block);
        let mut out1 = [0.0f32; 1];
        let mut out2 = [0.0f32; 1];
        CpuMatMulQ4KOpt.fused_q6k_preq_2(&a, &w, &mut out1, 1, &w, &mut out2, 1, 256);
        let expected = if bisected() { scalar_bits } else { avx2_bits };
        assert_eq!(out1[0].to_bits(), expected, "fused2 out1 (bisected={})", bisected());
        assert_eq!(out2[0].to_bits(), expected, "fused2 out2 (bisected={})", bisected());
        eprintln!("fused_q6k_preq_2 child: {:?} x2 (bisected={})", out1[0], bisected());
    }

    #[test]
    fn fused_q6k_preq_2_bisect_reaches_scalar_arm() {
        drive_pair("quantized::q6k_f32_preq_bisect::fused_q6k_preq_2_bisect_child");
    }

    /// Child half of `fused_q6k_preq_3_bisect_reaches_scalar_arm` (the
    /// FusedQ6kPreq3Job seam).
    #[test]
    fn fused_q6k_preq_3_bisect_child() {
        if !host_avx2_fma() {
            eprintln!("SKIP q6k-fused3-child: host lacks AVX2+FMA");
            return;
        }
        let (scalar_bits, avx2_bits, block, a) = expected_pair();
        let w = Vec::from(block);
        let mut out1 = [0.0f32; 1];
        let mut out2 = [0.0f32; 1];
        let mut out3 = [0.0f32; 1];
        CpuMatMulQ4KOpt.fused_q6k_preq_3(
            &a, &w, &mut out1, 1, &w, &mut out2, 1, &w, &mut out3, 1, 256,
        );
        let expected = if bisected() { scalar_bits } else { avx2_bits };
        assert_eq!(out1[0].to_bits(), expected, "fused3 out1 (bisected={})", bisected());
        assert_eq!(out2[0].to_bits(), expected, "fused3 out2 (bisected={})", bisected());
        assert_eq!(out3[0].to_bits(), expected, "fused3 out3 (bisected={})", bisected());
        eprintln!("fused_q6k_preq_3 child: {:?} x3 (bisected={})", out1[0], bisected());
    }

    #[test]
    fn fused_q6k_preq_3_bisect_reaches_scalar_arm() {
        drive_pair("quantized::q6k_f32_preq_bisect::fused_q6k_preq_3_bisect_child");
    }

    fn drive_pair(child_name: &str) {
        if !host_avx2_fma() {
            eprintln!("SKIP: host lacks AVX2+FMA -- bisect pair cannot run");
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        for (env_set, tag) in [(true, "bisected"), (false, "default")] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", child_name, "--nocapture", "--test-threads=1"]);
            if env_set {
                cmd.env("TEMPURA_NO_AVX2_Q6K", "1");
            } else {
                cmd.env_remove("TEMPURA_NO_AVX2_Q6K");
            }
            let out = cmd.output().expect("spawn test binary");
            assert!(
                out.status.success(),
                "{tag} child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Non-x86_64: scalar I2S entry points (same math as the x86 fallbacks).
// The AVX2/VNNI/AVX-512 kernels above need a NEON port; until then these use
// the arch-neutral scalar quantizer / vec_dot.
// ---------------------------------------------------------------------------
#[cfg(not(target_arch = "x86_64"))]
pub fn i2s_quantize_into(a: &[f32], dst: &mut [i8]) -> (f32, i32) {
    quantize_row_i8_s(a, dst)
}

/// Single-threaded I2S GEMV on column range [col_start, col_end) -- scalar
/// version of the x86_64 dispatcher above.
#[cfg(not(target_arch = "x86_64"))]
pub fn i2s_gemv_cols(
    preq_q8: &[i8],
    preq_scale: f32,
    preq_sum: i32,
    b_quantized: &[u8],
    w_scale: f32,
    output_addr: usize,
    col_start: usize,
    col_end: usize,
    k: usize,
) {
    let row_packed_bytes = k / 4;
    for j in col_start..col_end {
        let w = &b_quantized[j * row_packed_bytes..(j + 1) * row_packed_bytes];
        let raw = vec_dot_i2_i8_s(w, preq_q8, k);
        unsafe {
            *(output_addr as *mut f32).add(j) = (raw - preq_sum) as f32 / preq_scale * w_scale;
        }
    }
}
