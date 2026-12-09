//! Verus-verified ggml q8 quantize semantics -- unbounded
//!
//! Generalizes the fixed-dims Kani harnesses in
//! kernels/src/ggml/quantize.rs to ALL inputs (pure-integer parts only):
//!   - `q8_k_bsums_partition` (the Kani harness fixes k < 256): every
//!     (group, member) index of Q8_K's 16x16 bsums layout stays inside the
//!     block for ANY k divisible by 16;
//!   - `q8_k_bsums_sum_fits_i16` (the Kani harness symbolically samples 16
//!     i8s at unroll 17): the fold of ANY 16 values in [-128, 127] lands in
//!     [-2048, 2032], so the `as i16` in quantize_row_q8_k never truncates;
//!   - `q8_1_rowsum_fits_i32`: the same fold at 32 accumulates within
//!     [-4096, 4064] -- the `sum` accumulator of quantize_row_q8_1;
//!   - `q8_row_block_slice_in_bounds`: for a row of nb*QK elements, block
//!     i's slice [i*QK, (i+1)*QK) is in-bounds for EVERY i < nb (the
//!     `assert_eq!(src.len(), dst.len() * QK)` row invariant);
//!   - `quantized_row_size_conservation`: (k/bs)*ts == (k*ts)/bs whenever
//!     bs divides k -- the row-size arithmetic drops no elements.
//!
//! Excluded from Verus (f32-dependent, per the division of labor): the
//! amax/d/iscale float chain, roundf/nearest_int behavior, and the f16 scale
//! encoding -- those live in the Kani no-panic harnesses (fixed dims) and
//! the proptest value-range bounds in quantize.rs's `prop_tests`.

use vstd::prelude::*;
use vstd::seq::*;

verus! {

// Sum of qs[lo..hi) folding from the high end (the accumulator shape of the
// row loops).
spec fn sum_range(qs: Seq<int>, lo: int, hi: int) -> int
    decreases hi - lo,
{
    if lo >= hi {
        0
    } else {
        sum_range(qs, lo, hi - 1) + qs[hi - 1]
    }
}

// Partial folds of i8-class values stay within [-128n, 127n] regardless of
// order -- induction over the fold.
proof fn sum_i8_values_partial_bound(qs: Seq<int>, n: int)
    requires
        0 <= n <= qs.len(),
        forall|i: int| 0 <= i < qs.len() ==> {
            &&& #[trigger] qs[i] >= -128
            &&& qs[i] <= 127
        },
    ensures
        -128 * n <= sum_range(qs, 0, n) <= 127 * n,
    decreases n,
{
    if n > 0 {
        sum_i8_values_partial_bound(qs, n - 1);
        assert(sum_range(qs, 0, n) == sum_range(qs, 0, n - 1) + qs[n - 1]) by {
            reveal(sum_range);
        };
    }
}

// Q8_K bsums: 16 payloads per group, and the i16 field never truncates --
// for ALL inputs, generalizing the Kani harness q8_k_bsums_sum_fits_i16.
proof fn q8_k_bsums_sum_fits_i16_gen(qs: Seq<int>)
    requires
        qs.len() == 16,
        forall|i: int| 0 <= i < 16 ==> {
            &&& #[trigger] qs[i] >= -128
            &&& qs[i] <= 127
        },
    ensures {
        let s = sum_range(qs, 0, 16);
        &&& -2048 <= s <= 2032
        &&& s >= i16::MIN as int
        &&& s <= i16::MAX as int
    },
{
    sum_i8_values_partial_bound(qs, 16);
}

// Q8_1 rowsum: 32 accumulated i8s stay in [-4096, 4064] -- the `sum`
// accumulator of quantize_row_q8_1 can neither overflow i32 nor leave the
// tight band (also inside i16, so the f16 s-field product d*sum is bounded
// by 4064*|d|).
proof fn q8_1_rowsum_fits_i32_gen(qs: Seq<int>)
    requires
        qs.len() == 32,
        forall|i: int| 0 <= i < 32 ==> {
            &&& #[trigger] qs[i] >= -128
            &&& qs[i] <= 127
        },
    ensures {
        let s = sum_range(qs, 0, 32);
        &&& -4096 <= s <= 4064
        &&& s >= i32::MIN as int
        &&& s <= i32::MAX as int
    },
{
    sum_i8_values_partial_bound(qs, 32);
}

// Q8_K bsums partition for ANY row length: group j's members [16j, 16j+15]
// are all valid qs indices whenever k is a positive multiple of 16 and
// j < k/16 -- generalizes the Kani harness q8_k_bsums_partition (which
// fixes k < 256 so the 0..k/16 loop unwinds at 20).
proof fn q8_k_bsums_partition_gen(j: int, k: int)
    requires
        0 < k,
        k % 16 == 0,
        0 <= j < k / 16,
    ensures {
        &&& 0 <= j * 16
        &&& j * 16 + 15 < k
    },
{
    assert(k == 16 * (k / 16)) by (nonlinear_arith)
        requires k % 16 == 0, 0 < k;
    assert(j * 16 + 15 <= (k / 16 - 1) * 16 + 15 == k - 1) by (nonlinear_arith)
        requires 0 <= j < k / 16, k == 16 * (k / 16);
}

// Every block's source slice is in-bounds: with the row invariant
// src.len() == nb * QK, block i reads exactly [i*QK, (i+1)*QK).
proof fn q8_row_block_slice_in_bounds(i: int, nb: int, qk: int)
    requires
        0 <= i < nb,
        0 < qk,
    ensures {
        &&& 0 <= i * qk
        &&& i * qk + qk <= nb * qk
    },
{
    assert(0 <= i * qk) by (nonlinear_arith)
        requires 0 <= i, 0 < qk;
    assert(i * qk + qk <= nb * qk) by (nonlinear_arith)
        requires i < nb, 0 < qk, 0 <= i;
}

// quantized_row_size drops no elements: for any k divisible by the block
// size, (k/bs)*ts is exactly (k*ts)/bs -- block-count arithmetic and
// element arithmetic agree.
proof fn quantized_row_size_conservation(k: int, bs: int, ts: int)
    requires
        0 <= k,
        0 < bs,
        0 <= ts,
        k % bs == 0,
    ensures (k / bs) * ts == (k * ts) / bs,
{
    assert(k == (k / bs) * bs) by (nonlinear_arith)
        requires k % bs == 0, 0 <= k, 0 < bs;
    assert((k / bs) * ts == (k * ts) / bs) by (nonlinear_arith)
        requires k == (k / bs) * bs, 0 < bs, 0 <= ts;
}

fn main() {}

} // verus!
