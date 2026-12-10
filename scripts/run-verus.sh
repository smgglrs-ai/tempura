#!/bin/bash
# Run Verus deductive verification on verus-verified/ crate
#
# Unlike Kani (bounded model checking), Verus proves properties for ALL
# possible inputs using SMT-based deductive verification.
#
# Prerequisites:
#   Download Verus release from https://github.com/verus-lang/verus/releases
#   Unzip to ~/.local/verus/ (or set VERUS_PATH)
#   Rust stable toolchain: rustup install 1.96.0

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERUS_CRATE="$PROJECT_ROOT/verus-verified"

# Find Verus binary
VERUS_BIN="${VERUS_PATH:-$HOME/.local/verus/verus-x86-linux}/verus"

if [ ! -x "$VERUS_BIN" ]; then
    echo "Error: Verus binary not found at $VERUS_BIN"
    echo "Download from: https://github.com/verus-lang/verus/releases"
    echo "Unzip to ~/.local/verus/ or set VERUS_PATH"
    exit 1
fi

# Print version for reproducibility
echo "Verus: $($VERUS_BIN --version 2>&1 | head -3)"

# ---- Drift detection ----
echo ""
echo "=== Drift Detection ==="

# Count Kani harnesses across the project
KANI_COUNT=$(grep -rn '#\[kani::proof\]' --include='*.rs' "$PROJECT_ROOT/kernels" "$PROJECT_ROOT/engine" | wc -l)
VERUS_COUNT=$(grep -c 'proof fn' "$VERUS_CRATE"/src/*.rs 2>/dev/null | awk -F: '{s+=$2} END {print s}')

echo "Kani harnesses: $KANI_COUNT"
echo "Verus proofs:   $VERUS_COUNT"

# List Kani harnesses without Verus counterparts
KANI_NAMES=$(grep -rn '#\[kani::proof\]' --include='*.rs' "$PROJECT_ROOT/kernels" "$PROJECT_ROOT/engine" -A1 \
    | grep 'fn ' | grep -oP 'fn \w+' | sed 's/^fn //' | sort)
VERUS_NAMES=$(grep 'proof fn' "$VERUS_CRATE"/src/*.rs | grep -oP 'fn \w+' | sed 's/^fn //' | sort)

MISSING=$(comm -23 <(echo "$KANI_NAMES") <(echo "$VERUS_NAMES"))
if [ -n "$MISSING" ]; then
    echo ""
    echo "Kani harnesses without Verus counterparts ($(echo "$MISSING" | wc -l)):"
    echo "$MISSING" | sed 's/^/  /'
    echo ""
    echo "  (3 covered by proptest: head_dim_scale_never_zero_division,"
    echo "   int8_dequant_bounded_error, q4k_dequant_value_bounded)"
    echo "  (1 Kani-only: cpu_allreduce_is_identity -- runtime Vec execution)"
fi

# ---- Struct field drift detection ----
echo ""
echo "=== Struct Field Drift Detection ==="
DRIFT_ERRORS=0

# Compare struct fields: extract "pub field_name: type" from both source and Verus
check_struct_fields() {
    local struct_name="$1"
    local source_file="$2"
    local verus_file="$3"

    local src_fields=$(sed -n "/pub struct ${struct_name}/,/^}/p" "$source_file" \
        | grep 'pub \w\+:' | sed 's/.*pub //' | sed 's/,.*//' | sort)
    local verus_fields=$(sed -n "/pub struct ${struct_name}/,/^}/p" "$verus_file" \
        | grep 'pub \w\+:' | sed 's/.*pub //' | sed 's/,.*//' | sort)

    if [ -z "$src_fields" ] || [ -z "$verus_fields" ]; then
        return
    fi

    local missing=$(comm -23 <(echo "$src_fields") <(echo "$verus_fields"))
    local extra=$(comm -13 <(echo "$src_fields") <(echo "$verus_fields"))

    if [ -n "$missing" ]; then
        echo "  DRIFT: $struct_name -- fields in source but not in Verus:"
        echo "$missing" | sed 's/^/    /'
        DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
    fi
    if [ -n "$extra" ]; then
        echo "  DRIFT: $struct_name -- fields in Verus but not in source:"
        echo "$extra" | sed 's/^/    /'
        DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
    fi
}

# Compare trait methods: extract "fn method_name" from both source and Verus
check_trait_methods() {
    local trait_name="$1"
    local source_file="$2"
    local verus_file="$3"

    local src_methods=$(sed -n "/pub trait ${trait_name}/,/^}/p" "$source_file" \
        | grep 'fn \w\+' | grep -oP 'fn \w+' | sed 's/^fn //' | sort)
    local verus_methods=$(grep -oP 'fn \w+' "$verus_file" | sed 's/^fn //' | sort)

    if [ -z "$src_methods" ]; then
        return
    fi

    # Check trait methods exist as Verus proof or spec functions
    for method in $src_methods; do
        if ! grep -q "$method" "$verus_file" 2>/dev/null; then
            echo "  INFO: trait ${trait_name}::${method}() -- no Verus counterpart (may not need one)"
        fi
    done
}

# Struct field checks (source numeric fields vs Verus model fields)
check_struct_fields "KvCacheState" \
    "$PROJECT_ROOT/engine/src/kv_cache.rs" \
    "$VERUS_CRATE/src/kv_cache_invariant.rs" 2>/dev/null

check_struct_fields "PageAllocatorState" \
    "$PROJECT_ROOT/engine/src/kv_cache.rs" \
    "$VERUS_CRATE/src/page_allocator.rs" 2>/dev/null

check_struct_fields "BlockTableState" \
    "$PROJECT_ROOT/engine/src/kv_cache.rs" \
    "$VERUS_CRATE/src/block_table.rs" 2>/dev/null

check_struct_fields "SessionState" \
    "$PROJECT_ROOT/engine/src/session.rs" \
    "$VERUS_CRATE/src/session_consistency.rs" 2>/dev/null

# Trait contract checks
check_trait_methods "VerifiedKvCache" \
    "$PROJECT_ROOT/kernel-api/src/lib.rs" \
    "$VERUS_CRATE/src/kv_cache_invariant.rs" 2>/dev/null

check_trait_methods "VerifiedPageAllocator" \
    "$PROJECT_ROOT/kernel-api/src/lib.rs" \
    "$VERUS_CRATE/src/page_allocator.rs" 2>/dev/null

check_trait_methods "VerifiedBlockTable" \
    "$PROJECT_ROOT/kernel-api/src/lib.rs" \
    "$VERUS_CRATE/src/block_table.rs" 2>/dev/null

check_trait_methods "VerifiedSession" \
    "$PROJECT_ROOT/kernel-api/src/lib.rs" \
    "$VERUS_CRATE/src/session_consistency.rs" 2>/dev/null

check_trait_methods "VerifiedPrefixCache" \
    "$PROJECT_ROOT/kernel-api/src/lib.rs" \
    "$VERUS_CRATE/src/prefix_cache.rs" 2>/dev/null

if [ "$DRIFT_ERRORS" -gt 0 ]; then
    echo ""
    echo "WARNING: $DRIFT_ERRORS drift issue(s) detected!"
else
    echo "  All trait contracts and struct fields are in sync."
fi

# ---- Quant block layout drift detection ----
# Binds the #[repr(C)] quant block structs in kernels/src/ggml/blocks.rs to
# the Verus re-declarations in verus-verified/src/ggml_quants.rs (which model
# the blocks as scalars/Seq<u8> with hand-stated byte offsets/sizes). Three
# mechanical facts are checked per struct:
#   1. the ordered per-field byte sizes parsed from blocks.rs sum to the
#      BLOCK_*_SIZE const in blocks.rs (with the compile-time
#      assert_block_size! pinning that const to size_of, this also forbids
#      repr(C) padding entering a bound layout);
#   2. that const equals the Verus `pub spec const BLOCK_*_SIZE: nat`;
#   3. where the Verus module's block_size_constants() states a
#      "type_size=A+B+...=N" decomposition, the summand sequence equals the
#      parsed field sizes IN ORDER (the prefix sums are the field byte
#      offsets the Verus proofs reason about).
# The binding FAILS CLOSED: any mismatch, any unparsable field, any Verus
# const without a binding row, or any struct missing from blocks.rs exits 1.
echo ""
echo "=== Quant Block Layout Drift Detection (blocks.rs <-> ggml_quants.rs) ==="
LAYOUT_ERRORS=0

BLOCKS_SRC="$PROJECT_ROOT/kernels/src/ggml/blocks.rs"
VERUS_QUANTS="$VERUS_CRATE/src/ggml_quants.rs"

# Emit the ordered per-field byte sizes of a blocks.rs struct, one per line
# (so the prefix sums are the field byte offsets). Prints ERR on a field type
# the parser does not know -- new field shapes must be taught here, never
# silently skipped.
block_field_sizes() {
    local struct_name="$1"
    awk -v s="$struct_name" '
        index($0, "pub struct " s " {") > 0 { in_struct = 1; next }
        in_struct && /^}/ { in_struct = 0 }
        in_struct && $0 ~ /pub [A-Za-z_0-9]+:/ {
            line = $0
            sub(/\/\/.*/, "", line)
            sub(/^ *pub [A-Za-z_0-9]+: */, "", line)
            sub(/ *, *$/, "", line)
            size = 0
            if (substr(line, 1, 1) == "[") {
                split(line, parts, ";")
                t = parts[1]; sub(/^\[/, "", t); gsub(/ /, "", t)
                n = parts[2]; sub(/\].*/, "", n); gsub(/ /, "", n)
                if (t == "u8" || t == "i8") es = 1
                else if (t == "u16" || t == "i16") es = 2
                else if (t == "f32" || t == "u32" || t == "i32") es = 4
                else if (t == "f64" || t == "u64" || t == "i64") es = 8
                else { print "ERR"; next }
                size = n * es
            } else {
                if (line == "u8" || line == "i8") size = 1
                else if (line == "u16" || line == "i16") size = 2
                else if (line == "f32" || line == "u32" || line == "i32") size = 4
                else if (line == "f64" || line == "u64" || line == "i64") size = 8
                else { print "ERR"; next }
            }
            print size
        }
    ' "$BLOCKS_SRC"
}

# struct_name:const_name rows -- the intersection of blocks.rs SIZE consts and
# the Verus spec consts. Every Verus BLOCK_*_SIZE must appear here (checked
# below, fail-closed).
BLOCK_LAYOUT_BINDS=(
    "BlockQ4_0:BLOCK_Q4_0"
    "BlockQ4_1:BLOCK_Q4_1"
    "BlockQ5_0:BLOCK_Q5_0"
    "BlockQ5_1:BLOCK_Q5_1"
    "BlockQ8_0:BLOCK_Q8_0"
    "BlockQ8_1:BLOCK_Q8_1"
    "BlockQ2K:BLOCK_Q2K"
    "BlockQ3K:BLOCK_Q3K"
    "BlockQ4K:BLOCK_Q4K"
    "BlockQ5K:BLOCK_Q5K"
    "BlockQ6K:BLOCK_Q6K"
    "BlockQ8K:BLOCK_Q8K"
    "BlockTQ1_0:BLOCK_TQ1_0"
    "BlockTQ2_0:BLOCK_TQ2_0"
    # IQ family (IQ-0, 2026-12-10j): the tiled-unpack wave's formats
    "BlockIQ2XXS:BLOCK_IQ2XXS"
    "BlockIQ2XS:BLOCK_IQ2XS"
    "BlockIQ2S:BLOCK_IQ2S"
    "BlockIQ3XXS:BLOCK_IQ3XXS"
    "BlockIQ3S:BLOCK_IQ3S"
    "BlockIQ4XS:BLOCK_IQ4XS"
)

for bind in "${BLOCK_LAYOUT_BINDS[@]}"; do
    struct_name="${bind%%:*}"
    const_name="${bind##*:}"

    field_sizes=$(block_field_sizes "$struct_name")
    if [ -z "$field_sizes" ]; then
        echo "  DRIFT: struct ${struct_name} not found or has no parsable fields in kernels/src/ggml/blocks.rs"
        LAYOUT_ERRORS=$((LAYOUT_ERRORS + 1))
        continue
    fi
    if echo "$field_sizes" | grep -qx 'ERR'; then
        echo "  DRIFT: struct ${struct_name} has a field type the drift parser does not know (teach block_field_sizes -- never skip)"
        LAYOUT_ERRORS=$((LAYOUT_ERRORS + 1))
        continue
    fi

    computed_size=$(echo "$field_sizes" | awk '{s+=$1} END {print s}')
    field_decomp=$(echo "$field_sizes" | paste -sd+ -)

    src_const=$(grep -oP "pub const ${const_name}_SIZE: usize = \K[0-9]+" "$BLOCKS_SRC" || true)
    verus_const=$(grep -oP "pub spec const ${const_name}_SIZE: nat = \K[0-9]+" "$VERUS_QUANTS" || true)

    if [ -z "$src_const" ]; then
        echo "  DRIFT: const ${const_name}_SIZE missing from kernels/src/ggml/blocks.rs (struct ${struct_name} is bound)"
        LAYOUT_ERRORS=$((LAYOUT_ERRORS + 1))
        continue
    fi
    if [ -z "$verus_const" ]; then
        echo "  DRIFT: spec const ${const_name}_SIZE missing from verus-verified/src/ggml_quants.rs (struct ${struct_name} is bound)"
        LAYOUT_ERRORS=$((LAYOUT_ERRORS + 1))
        continue
    fi
    if [ "$computed_size" != "$src_const" ]; then
        echo "  DRIFT: blocks.rs struct ${struct_name} fields sum to ${computed_size} (${field_decomp}) but pub const ${const_name}_SIZE = ${src_const}"
        LAYOUT_ERRORS=$((LAYOUT_ERRORS + 1))
        continue
    fi
    if [ "$src_const" != "$verus_const" ]; then
        echo "  DRIFT: kernels/src/ggml/blocks.rs ${const_name}_SIZE = ${src_const} but verus-verified/src/ggml_quants.rs spec const = ${verus_const} (update BOTH sides or the Verus proofs reason about the wrong layout)"
        LAYOUT_ERRORS=$((LAYOUT_ERRORS + 1))
        continue
    fi

    # The Verus module's stated per-field byte offsets (comment decompositions
    # "type_size=A+B+...=N" in block_size_constants) vs the parsed field sizes
    # in order. Absent comment = not stated there, nothing to bind.
    verus_decomp=$(grep -B2 "^\s*${const_name}_SIZE == " "$VERUS_QUANTS" \
        | grep -oP 'type_size=\K[0-9]+(\+[0-9]+)*(?==)' | tail -1 || true)
    if [ -n "$verus_decomp" ] && [ "$verus_decomp" != "$field_decomp" ]; then
        echo "  DRIFT: blocks.rs struct ${struct_name} field sizes are ${field_decomp} but verus-verified/src/ggml_quants.rs states type_size=${verus_decomp}=${verus_const} (field offsets moved)"
        LAYOUT_ERRORS=$((LAYOUT_ERRORS + 1))
        continue
    fi

    echo "  ${struct_name}: fields ${field_decomp} = ${computed_size} == blocks.rs const == Verus spec const"
done

# Reverse coverage: every Verus BLOCK_*_SIZE spec const must be bound above.
for vc in $(grep -o 'BLOCK_[A-Z0-9_]*_SIZE' "$VERUS_QUANTS" | sort -u); do
    vc_base="${vc%_SIZE}"
    if ! printf '%s\n' "${BLOCK_LAYOUT_BINDS[@]}" | grep -q ":${vc_base}$"; then
        echo "  DRIFT: Verus spec const ${vc} has no blocks.rs binding row in BLOCK_LAYOUT_BINDS (add it -- a Verus-declared layout must not float free)"
        LAYOUT_ERRORS=$((LAYOUT_ERRORS + 1))
    fi
done

if [ "$LAYOUT_ERRORS" -gt 0 ]; then
    echo ""
    echo "ERROR: $LAYOUT_ERRORS quant block layout drift issue(s) -- the Verus"
    echo "re-declarations in verus-verified/src/ggml_quants.rs no longer match"
    echo "kernels/src/ggml/blocks.rs. Fix BOTH sides (or extend the parser for"
    echo "the new field shape) before trusting the Verus quant proofs."
    exit 1
fi

# ---- Run Verus verification ----
echo ""
echo "=== Running Verus Verification ==="
cd "$VERUS_CRATE"

MODULES=(
    # Indexing arithmetic (mirror Kani harnesses)
    kv_cache
    attention
    gpu_page_pool
    paged_attention
    rmsnorm
    layernorm
    rope
    matmul
    sampling
    turboquant
    quantized
    model
    speculative
    disaggregated
    net_transfer
    weights
    gguf
    # Struct/loop/monotonicity invariants (beyond Kani)
    kv_cache_invariant
    page_allocator
    block_table
    chunked_forward
    tick_monotonicity
    session_consistency
    speculative_invariant
    prefix_cache
    batch_scheduler
    model_config
    radix_tree
    token_generation
    forward_pass
    gqa
    fused_kernels
    medusa
    projection_shapes
    kv_append_advance
    sampling_penalties
    trace_invariant
    gpu_tiles
    paged_kv_cache
    causal_mask
    flash_tiles
    fp8
    weight_shapes
    lora
    trace_diff
    guided_decoding
    config_validation
    rope_frequency
    tensor_parallel
    fp8_kv_cache
    quantized_forward
    gguf_alignment
    position_encoding
    gpu_flash_attn
    gpu_quantized_gemm
    f16_encoding
    end_to_end
    i2s_bitnet
    i2s_vec_dot
    bitnet_forward
    layer_graph
    gpu_elementwise
    kv_rollback
    mma_fragments
    sampling_chain
    activations_moe
    tl2_lut
    f16_gemv
    i2s_multi_row
    f16_kv_cache
    q2_gemv_rows
    attention_decode
    q2_lut_tiles
    parallel_accumulator
    ggml_quants
    ggml_quantize
    ggml_tiled_unpack
    nvfp4
    deltanet
    mla
    hybrid_dispatch
    quantized_gemv
    gpu_kernels
    cpu_rmsnorm_variants
    cpu_attention_variants
)

TOTAL_VERIFIED=0
TOTAL_ERRORS=0

for mod in "${MODULES[@]}"; do
    echo ""
    echo "--- src/${mod}.rs ---"
    OUTPUT=$("$VERUS_BIN" "src/${mod}.rs" "$@" 2>&1)
    echo "$OUTPUT" | tail -1

    V=$(echo "$OUTPUT" | grep -oP '\d+ verified' | grep -oP '\d+' || echo 0)
    E=$(echo "$OUTPUT" | grep -oP '\d+ errors' | grep -oP '\d+' || echo 0)
    TOTAL_VERIFIED=$((TOTAL_VERIFIED + V))
    TOTAL_ERRORS=$((TOTAL_ERRORS + E))

    if [ "$E" -gt 0 ]; then
        echo "$OUTPUT"
    fi
done

echo ""
echo "=== Summary ==="
echo "Total: $TOTAL_VERIFIED verified, $TOTAL_ERRORS errors"

if [ "$TOTAL_ERRORS" -gt 0 ]; then
    exit 1
fi
