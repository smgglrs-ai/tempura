//! Verus-verified matrix multiply indexing -- unbounded proofs
//!
//! Proves standard GEMM indexing (A[i,p], B[p,j], O[i,j]), tiled
//! GEMM shared memory indexing, and the flat-index decomposition
//! roundtrip (idx -> (idx/n, idx%n)) for any valid matrix dimensions.

use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound};
use vstd::prelude::*;

verus! {

// ============================================================================
// Proof: standard matmul A[i*k+p], B[p*n+j], O[i*n+j] all in bounds
// ============================================================================

proof fn matmul_indices_in_bounds(
    m: nat,
    n: nat,
    k: nat,
    i: nat,
    j: nat,
    p: nat,
)
    requires
        m >= 1, n >= 1, k >= 1,
        i < m, j < n, p < k,
    ensures ({
        let a_len = m * k;
        let b_len = k * n;
        let o_len = m * n;
        &&& i * k + p < a_len
        &&& p * n + j < b_len
        &&& i * n + j < o_len
    }),
{
    // i*k+p < m*k: (i+1)*k <= m*k, and i*k + p < (i+1)*k
    assert((i + 1) * k <= m * k) by (nonlinear_arith) requires i < m;
    assert(i * k + k == (i + 1) * k) by (nonlinear_arith);

    assert((p + 1) * n <= k * n) by (nonlinear_arith) requires p < k;
    assert(p * n + n == (p + 1) * n) by (nonlinear_arith);

    assert((i + 1) * n <= m * n) by (nonlinear_arith) requires i < m;
    assert(i * n + n == (i + 1) * n) by (nonlinear_arith);
}

// ============================================================================
// Proof: tiled GEMM -- shared memory index ty*TILE+tx < TILE*TILE,
// and global indices row*n+col < m*n when row<m, col<n
// ============================================================================

proof fn gpu_tiled_gemm_smem_index_in_bounds(
    m_size: nat,
    n_size: nat,
    k_size: nat,
    tile: nat,
    block_y: nat,
    block_x: nat,
    ty: nat,
    tx: nat,
    t: nat,
)
    requires
        m_size >= 1, n_size >= 1, k_size >= 1,
        tile >= 1,
        block_y < ((m_size + tile - 1) as nat) / tile,
        block_x < ((n_size + tile - 1) as nat) / tile,
        ty < tile, tx < tile,
        t < ((k_size + tile - 1) as nat) / tile,
    ensures ({
        let smem_size = tile * tile;
        let smem_idx = ty * tile + tx;
        let row = block_y * tile + ty;
        let col = block_x * tile + tx;
        let a_col = t * tile + tx;
        &&& smem_idx < smem_size
        &&& (row < m_size && col < n_size ==> row * n_size + col < m_size * n_size)
        &&& (row < m_size && a_col < k_size ==> row * k_size + a_col < m_size * k_size)
    }),
{
    // smem: ty*tile+tx < tile*tile since ty < tile, tx < tile
    assert((ty + 1) * tile <= tile * tile) by (nonlinear_arith) requires ty < tile;
    assert(ty * tile + tile == (ty + 1) * tile) by (nonlinear_arith);

    let row = block_y * tile + ty;
    let col = block_x * tile + tx;
    let a_col = t * tile + tx;

    // row*n_size+col < m_size*n_size when row < m_size, col < n_size
    if row < m_size && col < n_size {
        assert(row * n_size + col < m_size * n_size)
            by (nonlinear_arith) requires row < m_size, col < n_size, n_size >= 1;
    }

    // row*k_size+a_col < m_size*k_size when row < m_size, a_col < k_size
    if row < m_size && a_col < k_size {
        assert(row * k_size + a_col < m_size * k_size)
            by (nonlinear_arith) requires row < m_size, a_col < k_size, k_size >= 1;
    }
}

// ============================================================================
// Proof: flat-index decomposition roundtrip -- the mul_mat par_run closures
// decompose the work index as row = idx/n, col = idx%n (wave-1 step 10).
// For ALL m>=1, n>=1, idx < m*n: row < m, col < n, row*n + col == idx.
// ============================================================================

proof fn flat_index_decomposition_roundtrip(
    m: nat,
    n: nat,
    idx: nat,
)
    requires
        m >= 1,
        n >= 1,
        idx < m * n,
    ensures ({
        let row = idx / n;
        let col = idx % n;
        &&& row < m
        &&& col < n
        &&& row * n + col == idx
    }),
{
    let row = idx / n;
    let col = idx % n;

    // Fundamental div/mod: idx == n * row + col and col < n.
    lemma_fundamental_div_mod(idx as int, n as int);
    lemma_mod_bound(idx as int, n as int);

    // row < m: n*row <= idx < m*n, so n*row < m*n; with n >= 1 this
    // forces row < m (row >= m would give idx >= m*n).
    assert((n as int) * (row as int) < (m as int) * (n as int)) by (nonlinear_arith)
        requires
            (idx as int) == (n as int) * (row as int) + (col as int),
            (idx as int) < (m as int) * (n as int);
    assert(row < m) by (nonlinear_arith)
        requires
            (n as int) * (row as int) < (m as int) * (n as int),
            (n as int) >= 1;
    assert(row * n + col == idx) by (nonlinear_arith)
        requires
            (idx as int) == (n as int) * (row as int) + (col as int);
}

fn main() {}

} // verus!
