//! Verus-verified GGUF tensor alignment -- unbounded proofs
//!
//! Proves: GGUF tensor data is aligned to 32 bytes, tensor offset
//! computation is valid, block count matches element count.

use vstd::prelude::*;

verus! {

// GGUF alignment requirement: tensor data starts at 32-byte boundary

// ============================================================================
// Proof: alignment padding computation
// ============================================================================

proof fn alignment_padding(offset: nat, alignment: nat)
    requires alignment >= 1,
    ensures ({
        let padding = if offset % alignment == 0 {
            0nat
        } else {
            (alignment - offset % alignment) as nat
        };
        let aligned_offset = offset + padding;
        aligned_offset % alignment == 0
    }),
{
    if offset % alignment != 0 {
        let padding = (alignment - offset % alignment) as nat;
        assert((offset + padding) % alignment == 0)
            by (nonlinear_arith)
            requires alignment >= 1, padding == (alignment - offset % alignment) as nat,
                     offset % alignment != 0;
    }
}

// ============================================================================
// Proof: 32-byte alignment for GGUF tensors
// ============================================================================

proof fn gguf_32_byte_alignment(offset: nat)
    ensures ({
        let padding = if offset % 32 == 0 { 0nat } else { (32 - offset % 32) as nat };
        let aligned = offset + padding;
        aligned % 32 == 0
    }),
{
    alignment_padding(offset, 32);
}

// ============================================================================
// Proof: Q4K tensor byte count = num_blocks * Q4K_BLOCK_BYTES
// ============================================================================

proof fn q4k_tensor_bytes(num_elements: nat)
    requires
        num_elements >= 256,
        num_elements % 256 == 0,
    ensures ({
        let num_blocks = num_elements / 256;
        let total_bytes = num_blocks * 144;
        &&& num_blocks >= 1
        &&& total_bytes >= 144
    }),
{
    assert(num_elements / 256 >= 1)
        by (nonlinear_arith) requires num_elements >= 256;
    assert((num_elements / 256) * 144 >= 144)
        by (nonlinear_arith) requires num_elements / 256 >= 1;
}

// ============================================================================
// Proof: Q6K tensor byte count = num_blocks * Q6K_BLOCK_BYTES
// ============================================================================

proof fn q6k_tensor_bytes(num_elements: nat)
    requires
        num_elements >= 256,
        num_elements % 256 == 0,
    ensures ({
        let num_blocks = num_elements / 256;
        let total_bytes = num_blocks * 210;
        &&& num_blocks >= 1
        &&& total_bytes >= 210
    }),
{
    assert(num_elements / 256 >= 1)
        by (nonlinear_arith) requires num_elements >= 256;
    assert((num_elements / 256) * 210 >= 210)
        by (nonlinear_arith) requires num_elements / 256 >= 1;
}

// ============================================================================
// Proof: TQ2 tensor byte count = num_blocks * TQ2_BLOCK_BYTES
// (models the GGUF loader's tensor_data_size entry for GgmlType::TQ2_0 =
// ggml TQ2_0, QK_K=256 / 66 B blocks -- byte-count arithmetic only; the
// element MAPPING facts are proved in ggml_quants.rs against the
// C-vector-gated kernels)
// ============================================================================

proof fn tq2_tensor_bytes(num_elements: nat)
    requires
        num_elements >= 256,
        num_elements % 256 == 0,
    ensures ({
        let num_blocks = num_elements / 256;
        let total_bytes = num_blocks * 66;
        &&& num_blocks >= 1
        &&& total_bytes >= 66
    }),
{
    assert(num_elements / 256 >= 1)
        by (nonlinear_arith) requires num_elements >= 256;
    assert((num_elements / 256) * 66 >= 66)
        by (nonlinear_arith) requires num_elements / 256 >= 1;
}

// ============================================================================
// Proof: TQ1_0 tensor byte count = num_blocks * 54 (added 2026-12-10 with
// the loader fix: the pre-alignment entry modeled the bitnet.cpp I2_S
// layout -- ne/4 + 4 bytes -- and under-read every real ggml TQ1_0 row;
// ggml block_tq1_0 = f16 d + qs[48] + qh[4] = 54 B per QK_K=256 block)
// ============================================================================

proof fn tq1_0_tensor_bytes(num_elements: nat)
    requires
        num_elements >= 256,
        num_elements % 256 == 0,
    ensures ({
        let num_blocks = num_elements / 256;
        let total_bytes = num_blocks * 54;
        &&& num_blocks >= 1
        &&& total_bytes >= 54
    }),
{
    assert(num_elements / 256 >= 1)
        by (nonlinear_arith) requires num_elements >= 256;
    assert((num_elements / 256) * 54 >= 54)
        by (nonlinear_arith) requires num_elements / 256 >= 1;
}

// ============================================================================
// Proof: tensor offset within file = header_size + sum of preceding tensor sizes
// ============================================================================

proof fn tensor_offset_cumulative(
    header_size: nat,
    preceding_bytes: nat,
    tensor_bytes: nat,
    file_size: nat,
)
    requires
        header_size + preceding_bytes + tensor_bytes <= file_size,
    ensures ({
        let offset = header_size + preceding_bytes;
        offset + tensor_bytes <= file_size
    }),
{
}

// ============================================================================
// Proof: 2D tensor has rows * cols elements
// ============================================================================

proof fn tensor_2d_elements(rows: nat, cols: nat)
    requires rows >= 1, cols >= 1,
    ensures rows * cols >= 1,
{
    assert(rows * cols >= 1) by (nonlinear_arith) requires rows >= 1, cols >= 1;
}

// ============================================================================
// Proof: weight tensor size for LLaMA projection
// ============================================================================

proof fn gguf_weight_tensor_size(
    out_dim: nat,
    in_dim: nat,
    block_size: nat,
    block_bytes: nat,
)
    requires
        out_dim >= 1,
        in_dim >= block_size,
        block_size >= 1,
        in_dim % block_size == 0,
    ensures ({
        let blocks_per_row = in_dim / block_size;
        let total_blocks = out_dim * blocks_per_row;
        let total_bytes = total_blocks * block_bytes;
        &&& blocks_per_row >= 1
        &&& total_blocks >= 1
    }),
{
    assert(in_dim / block_size >= 1)
        by (nonlinear_arith) requires in_dim >= block_size, block_size >= 1;
    assert(out_dim * (in_dim / block_size) >= 1)
        by (nonlinear_arith) requires out_dim >= 1, in_dim / block_size >= 1;
}

fn main() {}

} // verus!
