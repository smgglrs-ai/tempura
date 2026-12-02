//! Verus-verified MLA (Multi-head Latent Attention) identities -- unbounded
//! deductive proofs of the absorbed == decompressed equivalence recorded in
//! docs/status (2026-11-29 MLA entry, open-work item).
//!
//! The unit tests in engine/src/mla.rs prove the identity NUMERICALLY on
//! random samples; this module proves it for ALL inputs at the level of
//! EXACT arithmetic.
//!
//! IDEALIZATION (the honest gap, stated explicitly): values are modeled as
//! `int` -- the idealized real numbers with rounding EXCLUDED. The identity
//! is a polynomial identity over a commutative semiring: every step of the
//! proof uses only commutativity/associativity of + and distributivity of *,
//! none of it depends on the value domain. It therefore holds over the
//! exact reals (and over any commutative semiring). What is NOT proved is
//! anything about f32 rounding: the production paths accumulate in
//! different orders (per-head k_b absorb vs decompress-then-attend), and
//! f32 rounding makes the two orders differ at the ulp level. The numerical
//! tests bound that gap on samples; the rounding behavior itself is beyond
//! SMT reach and is covered by the DualPipeline/probe machinery instead.
//!
//! The two instantiations:
//!   1. SCORE IDENTITY (k_b absorb): for every head,
//!        sum_r (sum_o W[r][o] * q[o]) * c[r]            (absorbed)
//!      == sum_o q[o] * (sum_r W[r][o] * c[r])           (decompressed)
//!      i.e. q_abs . c == q . k_nope with k_nope = W^T c.
//!   2. V-PROJECTION LINEARITY (v_b up-projection through the attention
//!      weighted sum): for attention weights p and latent rows C[s][r],
//!        sum_s p[s] * (sum_r W[r] * C[s][r])            (attend, then up-project)
//!      == sum_r W[r] * (sum_s p[s] * C[s][r])           (up-project, then attend)
//!      This is what lets mla_attention_absorbed output the attention
//!      weighted sum of LATENTS (kv_lora wide) and the caller up-project
//!      through attn_v_b afterwards, instead of materializing per-head V.
//!
//! Both are instances of one master swap lemma over a flat row-major
//! matrix, proved by induction for ALL sizes and ALL values. All sums
//! recurse on explicit integer counts with the operand sequences held
//! fixed, so every recursive call preserves the shape invariant
//! `w.len() == rows * n1`.

use vstd::prelude::*;

verus! {

// ============================================================================
// Spec functions (exact-arithmetic idealization; values are int)
// ============================================================================

/// Dot product of matrix row `row` (row-major flat `w`, row width `n1`)
/// with vector `q`, over the first `cnt` columns:
/// sum_{i < cnt} w[row * n1 + i] * q[i].
pub open spec fn row_dot(w: Seq<int>, row: int, q: Seq<int>, cnt: int, n1: int) -> int
    decreases cnt
{
    if cnt <= 0 {
        0int
    } else {
        row_dot(w, row, q, cnt - 1, n1) + w[row * n1 + cnt - 1] * q[cnt - 1]
    }
}

/// Sum over the first `cnt` rows of w[r * n1 + o] * c[r] -- the o-th
/// "column dot" used by the decompressed form.
pub open spec fn col_sum(w: Seq<int>, o: int, c: Seq<int>, cnt: int, n1: int) -> int
    decreases cnt
{
    if cnt <= 0 {
        0int
    } else {
        col_sum(w, o, c, cnt - 1, n1) + w[(cnt - 1) * n1 + o] * c[cnt - 1]
    }
}

/// sum_{r < cnt} (w[r * n1 + o] * sc) * c[r] -- the absorbed form's
/// per-column contribution, scaled by sc.
pub open spec fn scaled_col_products(
    w: Seq<int>,
    o: int,
    c: Seq<int>,
    cnt: int,
    n1: int,
    sc: int,
) -> int
    decreases cnt
{
    if cnt <= 0 {
        0int
    } else {
        scaled_col_products(w, o, c, cnt - 1, n1, sc)
            + (w[(cnt - 1) * n1 + o] * sc) * c[cnt - 1]
    }
}

/// The ABSORBED partial score over the first `cnt` columns and `rows`
/// rows: sum_{r < rows} (row_dot(w, r, q, cnt, n1)) * c[r] -- q absorbed
/// through W then dotted with the latent c.
pub open spec fn absorbed(
    w: Seq<int>,
    q: Seq<int>,
    c: Seq<int>,
    rows: int,
    cnt: int,
    n1: int,
) -> int
    decreases rows
{
    if rows <= 0 {
        0int
    } else {
        absorbed(w, q, c, rows - 1, cnt, n1)
            + row_dot(w, rows - 1, q, cnt, n1) * c[rows - 1]
    }
}

/// The DECOMPRESSED partial score over the first `cnt` columns:
/// sum_{o < cnt} q[o] * (sum_{r < rows} w[r * n1 + o] * c[r]).
pub open spec fn decompressed(
    w: Seq<int>,
    q: Seq<int>,
    c: Seq<int>,
    cnt: int,
    rows: int,
    n1: int,
) -> int
    decreases cnt
{
    if cnt <= 0 {
        0int
    } else {
        decompressed(w, q, c, cnt - 1, rows, n1)
            + q[cnt - 1] * col_sum(w, cnt - 1, c, rows, n1)
    }
}

// ============================================================================
// Shape helper: the flat index (row * n1 + col) is inside w
// ============================================================================

proof fn lemma_flat_index_in_bounds(rows: int, row: int, col: int, n1: int)
    requires 0 <= row < rows, 0 <= col < n1, 1 <= n1
    ensures row * n1 + col < rows * n1
{
    assert(row * n1 + col < row * n1 + n1) by (nonlinear_arith)
        requires col < n1, n1 >= 1;
    assert(row * n1 + n1 <= rows * n1) by (nonlinear_arith)
        requires row < rows, n1 >= 1;
}

// ============================================================================
// Step lemmas
// ============================================================================

/// row_dot unfolds one column.
proof fn lemma_row_dot_step(w: Seq<int>, row: int, q: Seq<int>, cnt: int, n1: int)
    requires 1 <= cnt
    ensures row_dot(w, row, q, cnt, n1)
        == row_dot(w, row, q, cnt - 1, n1) + w[row * n1 + cnt - 1] * q[cnt - 1]
{
    // Direct from the definition (cnt >= 1 unfolds the recursion).
}

/// col_sum unfolds one row.
proof fn lemma_col_sum_step(w: Seq<int>, o: int, c: Seq<int>, cnt: int, n1: int)
    requires 1 <= cnt
    ensures col_sum(w, o, c, cnt, n1)
        == col_sum(w, o, c, cnt - 1, n1) + w[(cnt - 1) * n1 + o] * c[cnt - 1]
{
    // Direct from the definition.
}

/// Scale distributes over the column sum:
///   sum_{r < rows} (w[r*n1+o] * sc) * c[r] == sc * col_sum(w, o, c, rows, n1).
/// This is the per-column bridge between the two forms.
proof fn lemma_scaled_col_products_equals_scale(
    w: Seq<int>,
    o: int,
    c: Seq<int>,
    rows: int,
    n1: int,
    sc: int,
)
    requires
        0 <= o < n1,
        1 <= n1,
        0 <= rows <= c.len() as int,
        c.len() as int * n1 <= w.len() as int,
    ensures scaled_col_products(w, o, c, rows, n1, sc)
        == sc * col_sum(w, o, c, rows, n1)
    decreases rows
{
    if rows == 0 {
        assert(sc * 0int == 0int) by (nonlinear_arith);
    } else {
        lemma_scaled_col_products_equals_scale(w, o, c, rows - 1, n1, sc);
        let r = rows - 1;
        lemma_flat_index_in_bounds(rows, r, o, n1);
        let wv = w[r * n1 + o];
        let cv = c[r];
        assert((wv * sc) * cv == sc * (wv * cv)) by (nonlinear_arith);
        assert(scaled_col_products(w, o, c, rows, n1, sc)
            == scaled_col_products(w, o, c, r, n1, sc) + (wv * sc) * cv);
        assert(col_sum(w, o, c, rows, n1) == col_sum(w, o, c, r, n1) + wv * cv);
        assert(sc * (col_sum(w, o, c, r, n1) + wv * cv)
            == sc * col_sum(w, o, c, r, n1) + sc * (wv * cv)) by (nonlinear_arith);
    }
}

/// absorbed with zero columns is exactly zero (row_dot(.., 0, ..) == 0).
proof fn lemma_absorbed_zero_cnt(w: Seq<int>, q: Seq<int>, c: Seq<int>, rows: int, n1: int)
    requires 0 <= rows <= c.len() as int
    ensures absorbed(w, q, c, rows, 0, n1) == 0int
    decreases rows
{
    if rows == 0 {
    } else {
        lemma_absorbed_zero_cnt(w, q, c, rows - 1, n1);
        assert(row_dot(w, rows - 1, q, 0, n1) == 0int);
        assert(absorbed(w, q, c, rows, 0, n1) == 0int + 0int * c[rows - 1]);
        assert(0int * c[rows - 1] == 0int) by (nonlinear_arith);
    }
}

/// The absorbed form advances one column exactly like the decompressed
/// form: adding column o = cnt-1 contributes
///   sum_r (w[r*n1+o] * q[o]) * c[r]  ==  q[o] * col_sum(w, o, c, rows, n1).
proof fn lemma_absorbed_step(
    w: Seq<int>,
    q: Seq<int>,
    c: Seq<int>,
    rows: int,
    cnt: int,
    n1: int,
)
    requires
        1 <= cnt <= n1,
        1 <= n1,
        0 <= rows <= c.len() as int,
        c.len() as int * n1 <= w.len() as int,
    ensures absorbed(w, q, c, rows, cnt, n1)
        == absorbed(w, q, c, rows, cnt - 1, n1)
            + scaled_col_products(w, cnt - 1, c, rows, n1, q[cnt - 1])
    decreases rows
{
    let o = cnt - 1;
    let sc = q[o];
    if rows == 0 {
        assert(scaled_col_products(w, o, c, 0, n1, sc) == 0int);
    } else {
        lemma_absorbed_step(w, q, c, rows - 1, cnt, n1);
        let r = rows - 1;
        lemma_flat_index_in_bounds(rows, r, o, n1);
        // unfold row_dot at the new column
        lemma_row_dot_step(w, r, q, cnt, n1);
        // unfold absorbed at row r
        assert(absorbed(w, q, c, rows, cnt, n1)
            == absorbed(w, q, c, r, cnt, n1)
                + (row_dot(w, r, q, cnt - 1, n1) + w[r * n1 + o] * sc) * c[r]);
        assert(absorbed(w, q, c, rows, cnt - 1, n1)
            == absorbed(w, q, c, r, cnt - 1, n1)
                + row_dot(w, r, q, cnt - 1, n1) * c[r]);
        // unfold scaled_col_products at row r
        assert(scaled_col_products(w, o, c, rows, n1, sc)
            == scaled_col_products(w, o, c, r, n1, sc)
                + (w[r * n1 + o] * sc) * c[r]);
        // combine by IH + distributivity
        let a = absorbed(w, q, c, r, cnt, n1);
        let b = absorbed(w, q, c, r, cnt - 1, n1);
        let rd = row_dot(w, r, q, cnt - 1, n1);
        let sp = scaled_col_products(w, o, c, r, n1, sc);
        let wv = w[r * n1 + o];
        let cv = c[r];
        assert(a == b + sp); // IH
        assert((rd + wv * sc) * cv == rd * cv + (wv * sc) * cv) by (nonlinear_arith);
        assert(a + (rd + wv * sc) * cv
            == b + rd * cv + sp + (wv * sc) * cv) by (nonlinear_arith)
            requires a == b + sp;
    }
}

// ============================================================================
// MASTER SWAP LEMMA: absorbed == decompressed, for ALL sizes and values
// ============================================================================

/// For every column prefix length cnt (0 <= cnt <= n1) and row count:
///   absorbed(w, q, c, rows, cnt, n1) == decompressed(w, q, c, cnt, rows, n1)
/// At cnt == n1 this is the full MLA identity.
pub proof fn lemma_mla_swap(
    w: Seq<int>,
    q: Seq<int>,
    c: Seq<int>,
    rows: int,
    cnt: int,
    n1: int,
)
    requires
        1 <= n1,
        0 <= cnt <= n1,
        cnt <= q.len() as int,
        rows == c.len() as int,
        c.len() as int * n1 <= w.len() as int,
    ensures absorbed(w, q, c, rows, cnt, n1) == decompressed(w, q, c, cnt, rows, n1)
    decreases cnt
{
    if cnt == 0 {
        lemma_absorbed_zero_cnt(w, q, c, rows, n1);
        assert(decompressed(w, q, c, 0, rows, n1) == 0int);
    } else {
        lemma_mla_swap(w, q, c, rows, cnt - 1, n1);
        lemma_absorbed_step(w, q, c, rows, cnt, n1);
        lemma_scaled_col_products_equals_scale(w, cnt - 1, c, rows, n1, q[cnt - 1]);
        // absorbed(cnt) = absorbed(cnt-1) + scaled_products
        //              = absorbed(cnt-1) + q[o] * col_sum
        //              = decompressed(cnt-1) + q[o] * col_sum     [IH]
        //              = decompressed(cnt)
    }
}

// ============================================================================
// Instantiation 1: the MLA score identity (k_b absorb)
// ============================================================================

/// The per-head MLA attention score in the two equivalent forms, exact
/// arithmetic. `w_uk` is the per-head W_UK in GGUF row-major layout
/// [kv_lora][qk_nope] (w[r * nope + o]), `q_nope` the head's q_nope,
/// `c_kv` the latent. The rope part q_pe . k_pe is IDENTICAL in both
/// forms (not duplicated here); adding a common term preserves equality.
pub proof fn mla_score_absorbed_equals_decompressed(
    w_uk: Seq<int>,   // [kv_lora * qk_nope] row-major
    q_nope: Seq<int>, // [qk_nope]
    c_kv: Seq<int>,   // [kv_lora]
)
    requires
        c_kv.len() as int * q_nope.len() as int <= w_uk.len() as int,
        q_nope.len() as int >= 1,
    ensures
        // absorbed: (W_UK^T q_nope) . c_kv
        absorbed(w_uk, q_nope, c_kv, c_kv.len() as int, q_nope.len() as int, q_nope.len() as int)
        == // decompressed: q_nope . (W_UK c_kv)
        decompressed(w_uk, q_nope, c_kv, q_nope.len() as int, c_kv.len() as int, q_nope.len() as int)
{
    lemma_mla_swap(
        w_uk, q_nope, c_kv,
        c_kv.len() as int, q_nope.len() as int, q_nope.len() as int,
    );
}

// ============================================================================
// Instantiation 2: v_b up-projection linearity through the attention sum
// ============================================================================

/// Attention-then-up-project == up-project-then-attend, exact arithmetic.
/// `c_latent` is the latent cache rows [n_tokens * kv_lora] row-major,
/// `p_attn` the attention softmax weights over those tokens, `w_v` one
/// output row of attn_v_b ([kv_lora]).
///
///   sum_s p[s] * (sum_r w_v[r] * C[s][r])   (mla_attention_absorbed's
///                                            weighted latent sum, then the
///                                            caller's v_b GEMM)
/// == sum_r w_v[r] * (sum_s p[s] * C[s][r])  (per-head V = w_v . C[s],
///                                            then classical attention)
///
/// This is the master swap with w := C (rows = tokens), q := w_v,
/// c := p.
pub proof fn mla_v_projection_linear(
    c_latent: Seq<int>, // [n_tokens * kv_lora] row-major
    p_attn: Seq<int>,   // [n_tokens] attention weights
    w_v: Seq<int>,      // [kv_lora] one v_b output row
)
    requires
        p_attn.len() as int * w_v.len() as int <= c_latent.len() as int,
        w_v.len() as int >= 1,
    ensures
        absorbed(c_latent, w_v, p_attn, p_attn.len() as int, w_v.len() as int, w_v.len() as int)
        == decompressed(c_latent, w_v, p_attn, w_v.len() as int, p_attn.len() as int, w_v.len() as int)
{
    lemma_mla_swap(
        c_latent, w_v, p_attn,
        p_attn.len() as int, w_v.len() as int, w_v.len() as int,
    );
}

// ============================================================================
// Concrete sanity checks (the same shapes the engine unit tests sample)
// ============================================================================

proof fn check_mla_swap_concrete()
    ensures ({
        // W = [[1,2],[3,4],[5,6]] (3 rows x 2 cols), q = [7,8], c = [9,10,11]
        // rows: 1*7+2*8=23, 3*7+4*8=53, 5*7+6*8=83
        // absorbed = 23*9 + 53*10 + 83*11 = 207+530+913 = 1650
        // col0 = 1*9+3*10+5*11 = 94; col1 = 2*9+4*10+6*11 = 124
        // decompressed = 7*94 + 8*124 = 658 + 992 = 1650
        let w = seq![1int, 2int, 3int, 4int, 5int, 6int];
        let q = seq![7int, 8int];
        let c = seq![9int, 10int, 11int];
        &&& absorbed(w, q, c, 3, 2, 2) == decompressed(w, q, c, 2, 3, 2)
    })
{
    let w = seq![1int, 2int, 3int, 4int, 5int, 6int];
    let q = seq![7int, 8int];
    let c = seq![9int, 10int, 11int];
    lemma_mla_swap(w, q, c, 3, 2, 2);
}

proof fn check_v_projection_concrete()
    ensures ({
        // C = [[1,2],[3,4]] (2 tokens x 2 latent), p = [1,3] (weights
        // scaled by 4 to stay integral), w_v = [5,6]
        // attend-then-up: t0: 5*1+6*2=17, t1: 5*3+6*4=39 -> 1*17+3*39=134
        // up-then-attend: r0: 1*1+3*3=10, r1: 2*1+3*4=14 -> 5*10+6*14=134
        let cmat = seq![1int, 2int, 3int, 4int];
        let p = seq![1int, 3int];
        let wv = seq![5int, 6int];
        &&& absorbed(cmat, wv, p, 2, 2, 2) == decompressed(cmat, wv, p, 2, 2, 2)
    })
{
    let cmat = seq![1int, 2int, 3int, 4int];
    let p = seq![1int, 3int];
    let wv = seq![5int, 6int];
    lemma_mla_swap(cmat, wv, p, 2, 2, 2);
}

// ============================================================================
// Indexing safety for engine/src/mla.rs mla_attention_absorbed (integer
// bounds, all inputs)
// ============================================================================

/// The latent row index s * row + i stays inside k_rows for every
/// attended position and latent column.
proof fn mla_latent_row_index_in_bounds(
    kv_len: int,
    kv_lora: int,
    rope_dim: int,
    s: int,
    i: int,
)
    requires
        kv_len >= 1,
        kv_lora >= 1,
        rope_dim >= 1,
        0 <= s < kv_len,
        0 <= i < kv_lora + rope_dim,
    ensures
        0 <= s * (kv_lora + rope_dim) + i,
        s * (kv_lora + rope_dim) + i < kv_len * (kv_lora + rope_dim),
{
    let row = kv_lora + rope_dim;
    assert(s * row + i < s * row + row) by (nonlinear_arith)
        requires i < row, row >= 1;
    assert(s * row + row <= kv_len * row) by (nonlinear_arith)
        requires s < kv_len, row >= 1;
}

/// The q row index (t * n_heads + h) * row + i stays inside q for the
/// same shapes.
proof fn mla_q_index_in_bounds(
    seq_len: int,
    n_heads: int,
    kv_lora: int,
    rope_dim: int,
    t: int,
    h: int,
    i: int,
)
    requires
        seq_len >= 1,
        n_heads >= 1,
        kv_lora >= 1,
        rope_dim >= 1,
        0 <= t < seq_len,
        0 <= h < n_heads,
        0 <= i < kv_lora + rope_dim,
    ensures
        0 <= (t * n_heads + h) * (kv_lora + rope_dim) + i,
        (t * n_heads + h) * (kv_lora + rope_dim) + i
            < seq_len * n_heads * (kv_lora + rope_dim),
{
    let row = kv_lora + rope_dim;
    let head = t * n_heads + h;
    assert(t * n_heads + h < seq_len * n_heads) by (nonlinear_arith)
        requires t < seq_len, n_heads >= 1, h < n_heads;
    assert(head * row + i < head * row + row) by (nonlinear_arith)
        requires i < row, row >= 1;
    assert(head * row + row <= seq_len * n_heads * row) by (nonlinear_arith)
        requires head < seq_len * n_heads, row >= 1;
}

/// The output index (t * n_heads + h) * kv_lora + i stays inside out.
proof fn mla_out_index_in_bounds(
    seq_len: int,
    n_heads: int,
    kv_lora: int,
    t: int,
    h: int,
    i: int,
)
    requires
        seq_len >= 1,
        n_heads >= 1,
        kv_lora >= 1,
        0 <= t < seq_len,
        0 <= h < n_heads,
        0 <= i < kv_lora,
    ensures
        0 <= (t * n_heads + h) * kv_lora + i,
        (t * n_heads + h) * kv_lora + i < seq_len * n_heads * kv_lora,
{
    let head = t * n_heads + h;
    assert(t * n_heads + h < seq_len * n_heads) by (nonlinear_arith)
        requires t < seq_len, n_heads >= 1, h < n_heads;
    assert(head * kv_lora + i < head * kv_lora + kv_lora) by (nonlinear_arith)
        requires i < kv_lora, kv_lora >= 1;
    assert(head * kv_lora + kv_lora <= seq_len * n_heads * kv_lora) by (nonlinear_arith)
        requires head < seq_len * n_heads, kv_lora >= 1;
}

/// Causality arithmetic: query t of a step starting at q_start attends
/// exactly [0, q_start + t + 1) -- the mask length is positive and at
/// most kv_len.
proof fn mla_causal_attend_bounds(seq_len: int, kv_len: int, t: int)
    requires
        seq_len >= 1,
        kv_len >= seq_len,
        0 <= t < seq_len,
    ensures
        1 <= kv_len - seq_len + t + 1,
        kv_len - seq_len + t + 1 <= kv_len,
{
}

/// MlaRope::apply indexing: the in-place rotation touches
/// base + j*2 + {0,1} with base = (t*n_heads + h)*stride + rope_off;
/// all inside x when rope_off + rope_dim <= stride (the MLA layout
/// invariant: the rope portion fits inside the head stride).
proof fn mla_rope_apply_index_in_bounds(
    seq_len: int,
    n_heads: int,
    stride: int,
    rope_off: int,
    rope_dim: int,
    t: int,
    h: int,
    j: int,
)
    requires
        seq_len >= 1,
        n_heads >= 1,
        stride >= 1,
        rope_dim >= 2,
        rope_dim % 2 == 0,
        rope_off >= 0,
        rope_off + rope_dim <= stride,
        0 <= t < seq_len,
        0 <= h < n_heads,
        0 <= j < rope_dim / 2,
    ensures
        0 <= (t * n_heads + h) * stride + rope_off + j * 2,
        (t * n_heads + h) * stride + rope_off + j * 2 + 1
            < seq_len * n_heads * stride,
{
    let head = t * n_heads + h;
    assert(t * n_heads + h < seq_len * n_heads) by (nonlinear_arith)
        requires t < seq_len, n_heads >= 1, h < n_heads;
    assert(j * 2 + 1 < rope_dim) by (nonlinear_arith)
        requires j < rope_dim / 2, rope_dim % 2 == 0, rope_dim >= 2;
    assert(rope_off + j * 2 + 1 < stride) by (nonlinear_arith)
        requires rope_off + rope_dim <= stride, j * 2 + 1 < rope_dim;
    assert(head * stride + stride <= seq_len * n_heads * stride) by (nonlinear_arith)
        requires head < seq_len * n_heads, stride >= 1;
}

} // verus!

fn main() {}
