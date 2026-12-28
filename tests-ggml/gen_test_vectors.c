// Generate test vectors by calling ggml's quantize/dequantize directly.
// Outputs binary files that Rust tests compare against.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/wait.h>
#include <immintrin.h>

// ggml graph-compute API (the IQ-0 C-tiled-output probe drives a REAL
// mul_mat through the CPU backend so the tiled path and the stock
// vec_dot path both run in-process on identical inputs).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

// Direct function declarations from ggml-quants.h
void quantize_row_q8_0_ref(const float *x, void *y, int64_t k);
void quantize_row_q8_1_ref(const float *x, void *y, int64_t k);
void quantize_row_q8_K_ref(const float *x, void *y, int64_t k);
void quantize_row_q4_0_ref(const float *x, void *y, int64_t k);
void quantize_row_q4_K_ref(const float *x, void *y, int64_t k);
void quantize_row_q5_K_ref(const float *x, void *y, int64_t k);
void quantize_row_q6_K_ref(const float *x, void *y, int64_t k);
void quantize_row_q2_K_ref(const float *x, void *y, int64_t k);
void quantize_row_q3_K_ref(const float *x, void *y, int64_t k);
void dequantize_row_q4_0(const void *x, float *y, int64_t k);
void dequantize_row_q4_K(const void *x, float *y, int64_t k);
void dequantize_row_q5_K(const void *x, float *y, int64_t k);
void dequantize_row_q6_K(const void *x, float *y, int64_t k);
void dequantize_row_q2_K(const void *x, float *y, int64_t k);
void dequantize_row_q3_K(const void *x, float *y, int64_t k);
void dequantize_row_q8_0(const void *x, float *y, int64_t k);
void quantize_row_iq4_nl_ref(const float *x, void *y, int64_t k);
void quantize_row_iq4_xs_ref(const float *x, void *y, int64_t k);
void dequantize_row_iq4_nl(const void *x, float *y, int64_t k);
void dequantize_row_iq4_xs(const void *x, float *y, int64_t k);
// Grid family (IQ-0, 2026-12-10j): the dequant oracles closing the format
// coverage hole for iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s.
void dequantize_row_iq2_xxs(const void *x, float *y, int64_t k);
void dequantize_row_iq2_xs(const void *x, float *y, int64_t k);
void dequantize_row_iq2_s(const void *x, float *y, int64_t k);
void dequantize_row_iq3_xxs(const void *x, float *y, int64_t k);
// IQ-1: the CPU mul_mat driver's from_float for Q8_K (the wdata both
// tiled-probe arms consume).
void quantize_row_q8_K(const float *x, void *y, int64_t k);
void dequantize_row_iq3_s(const void *x, float *y, int64_t k);
// Ternary formats (upstream ggml: TQ1_0/TQ2_0 from the TriLM/BitNet
// ternary-packing PR; upstream Q2_0 = the group-64 2-bit format the
// PrismML Bonsai models use). NOTE: PrismML Q1_0 has NO upstream
// counterpart -- it is tempura-only and stays OUT of this oracle.
void quantize_row_q2_0_ref(const float *x, void *y, int64_t k);
void dequantize_row_q2_0(const void *x, float *y, int64_t k);
void quantize_row_tq2_0_ref(const float *x, void *y, int64_t k);
void dequantize_row_tq2_0(const void *x, float *y, int64_t k);
void quantize_row_tq1_0_ref(const float *x, void *y, int64_t k);
void dequantize_row_tq1_0(const void *x, float *y, int64_t k);
// Legacy scalar-only basic quants (wave-1 step 4): Q4_1/Q5_0/Q5_1 ship
// scalar-only in tempura (no SIMD twin to bit-match) and their vec_dot
// refs were never exercised by a real model before this oracle.
void quantize_row_q4_1_ref(const float *x, void *y, int64_t k);
void dequantize_row_q4_1(const void *x, float *y, int64_t k);
void quantize_row_q5_0_ref(const float *x, void *y, int64_t k);
void dequantize_row_q5_0(const void *x, float *y, int64_t k);
void quantize_row_q5_1_ref(const float *x, void *y, int64_t k);
void dequantize_row_q5_1(const void *x, float *y, int64_t k);
// Micro-FP formats (wave-1 step 4 layout check): BlockMxfp4 17 B
// ({ u8 e E8M0; u8 qs[16] E2M1 }) and BlockNvfp4 36 B ({ u8 d[4] UE4M3
// per-16 sub-block scales; u8 qs[32] }).
void quantize_row_mxfp4_ref(const float *x, void *y, int64_t k);
void dequantize_row_mxfp4(const void *x, float *y, int64_t k);
void quantize_row_nvfp4_ref(const float *x, void *y, int64_t k);
void dequantize_row_nvfp4(const void *x, float *y, int64_t k);
// The IQ-format vec_dot oracles (the decode/SIMD leg, docs/iq-tiled-design.md
// oracle item 2): the SCALAR GENERIC symbols are the bit-exact admission for
// the Rust scalar registry arms; the ARCH symbols (ggml_vec_dot_iq4_*) carry
// whatever SIMD fold the pinned build compiled -- on the AVX2-only pin build
// that is upstream's own AVX2 arm, the bit-exact fold pin for the Rust AVX2
// decode kernels.
void ggml_vec_dot_iq4_nl_q8_0_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq4_nl_q8_0(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq4_xs_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
// IQ-3 (2026-12-22): the grid-family vec_dot oracles -- the coverage gap
// that let the registry's iq2_xxs aux8 bug live (no C dot vector gated
// any grid format's REGISTRY row; the IQ-0 tile proptest had pinned the
// tile against the _generic only). The generic symbols are the bit-exact
// admission for the Rust scalar registry arms; the ARCH symbols carry
// the pin build's SIMD fold. iq2_s/iq3_xxs/iq3_s have exported
// quantize_row_*_ref; iq2_xxs/iq2_xs ride the internal quantize_iq2_*
// entries (all-ones imatrix -- the pin REQUIRES quant_weights) -- non-static
// in libggml-base, declared locally
// like the vec_dots above.
void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq2_s_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq3_s_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq2_xxs_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq2_xs_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq2_s_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq3_xxs_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_iq3_s_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);

// ggml's own f32 dot (ggml-cpu/vec.cpp:11 at the pin): the ARCH arm of
// the SCAFFOLD SIMD R1-2 f32dot dump pair -- the SIMD fold the pinned
// build compiled (the generic #else branch has NO exported symbol, so
// the generator replicates it inline; see the f32dot section in main).
void ggml_vec_dot_f32(int n, float * GGML_RESTRICT s, size_t bs, const float * GGML_RESTRICT x, size_t bx, const float * GGML_RESTRICT y, size_t by, int nrc);

// ggml's own vec_dot kernels (the SCALAR generic forms, from
// ggml-cpu/quants.c -- the numerics oracle for the Rust translation).
// Strides are unused by the generic kernels at nrc==1; pass block sizes.
void ggml_vec_dot_q4_0_q8_0_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q8_0_q8_0_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q4_K_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q5_K_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q6_K_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q2_K_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q3_K_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q2_0_q8_0_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_tq2_0_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_tq1_0_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q4_1_q8_1_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q5_0_q8_0_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q5_1_q8_1_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_mxfp4_q8_0_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_nvfp4_q8_0_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
// Current ggml-cpu vec_dot ABI (ggml-cpu/quants.h): strides in bytes, nrc=1.
void ggml_vec_dot_q4_K_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
void ggml_vec_dot_q6_K_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
// REQUIRED before any ggml-cpu vec_dot call: the modern dispatcher's
// function-pointer tables start unset and the call SILENTLY returns 0.0f
// without this (found twice — 2026-12-09 and, root-caused to this exact
// mechanism, 2026-12-24: the all-zero dot vectors).
void ggml_cpu_init(void);

static void write_file(const char *name, const void *data, size_t len) {
    FILE *f = fopen(name, "wb");
    if (!f) { perror(name); exit(1); }
    fwrite(data, 1, len, f);
    fclose(f);
    printf("  wrote %s (%zu bytes)\n", name, len);
}

static void gen_activations(float *buf, int n, int seed) {
    for (int i = 0; i < n; i++) {
        float phase = (float)(i + seed) * 0.1f;
        buf[i] = sinf(phase) * 0.5f + 0.1f;
    }
}

// The pin's AVX-512 ggml_vec_dot_f32 arm, transcribed verbatim from
// ggml/src/ggml-cpu/vec.cpp (the x86 GGML_SIMD #else branch) with
// simd-mappings.h's GGML_F32x16 macros expanded: GGML_F32_STEP 64,
// GGML_F32_EPR 16, GGML_F32_ARR 4; GGML_F32x16_FMA(a,b,c) =
// _mm512_fmadd_ps(b,c,a); GGML_F32x16_REDUCE = the offset-halving fold
// (x[0]+=x[2], x[1]+=x[3], x[0]+=x[1]) + _mm512_reduce_add_ps(x[0]);
// leftovers accumulate into the f32 sumf exactly as the GGML_SIMD arm
// does. Call ONLY behind __builtin_cpu_supports("avx512f").
__attribute__((target("avx512f")))
static float f32_dot_avx512_transcription(int n, const float * x, const float * y) {
    const int np = (n & ~(64 - 1));
    __m512 sum[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(),
                      _mm512_setzero_ps(), _mm512_setzero_ps() };
    for (int i = 0; i < np; i += 64) {
        for (int j = 0; j < 4; j++) {
            __m512 ax = _mm512_loadu_ps(x + i + j*16);
            __m512 ay = _mm512_loadu_ps(y + i + j*16);
            sum[j] = _mm512_fmadd_ps(ax, ay, sum[j]);
        }
    }
    sum[0] = _mm512_add_ps(sum[0], sum[2]);
    sum[1] = _mm512_add_ps(sum[1], sum[3]);
    sum[0] = _mm512_add_ps(sum[0], sum[1]);
    float sumf = _mm512_reduce_add_ps(sum[0]);
    for (int i = np; i < n; ++i) {
        sumf += x[i]*y[i];
    }
    return sumf;
}

// The tiled-probe graph: mul_mat(f32[m,k] x IQ4_XS[n,k]) through the CPU
// backend at n_threads=1 (fully deterministic: every dst element is computed
// by exactly one chunk/window in both arms). Returns a malloc'd [m,n] f32
// copy (dst[j * n + i]: activation row j, weight row i), or NULL on failure.
static float * probe_compute_mul_mat(const void * weights, const float * acts,
                                     int n, int k, int m) {
    struct ggml_init_params ip = { 64 * 1024 * 1024, NULL, false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) return NULL;

    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_XS, k, n);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    if (!w || !a) { ggml_free(ctx); return NULL; }
    memcpy(w->data, weights, (size_t)n * ggml_row_size(GGML_TYPE_IQ4_XS, k));
    memcpy(a->data, acts, (size_t)m * k * sizeof(float));

    struct ggml_tensor * out = ggml_mul_mat(ctx, w, a);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t be = ggml_backend_cpu_init();
    if (!be) { ggml_free(ctx); return NULL; }
    ggml_backend_cpu_set_n_threads(be, 1);
    enum ggml_status st = ggml_backend_graph_compute(be, gf);
    float * copy = NULL;
    if (st == GGML_STATUS_SUCCESS && out->data) {
        copy = malloc((size_t)m * n * sizeof(float));
        memcpy(copy, out->data, (size_t)m * n * sizeof(float));
    } else {
        fprintf(stderr, "probe graph compute failed: status=%d\n", (int)st);
    }
    ggml_backend_free(be);
    ggml_free(ctx);
    return copy;
}

int main() {
    ggml_cpu_init();

    printf("Generating ggml test vectors...\n");

    // -- Q4_0 -----------------------------------------------------------
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 42);

        int nb = k / 32;
        size_t q4_bytes = nb * 18;
        void *q4_data = calloc(1, q4_bytes);
        quantize_row_q4_0_ref(src, q4_data, k);

        float deq[256];
        dequantize_row_q4_0(q4_data, deq, k);

        size_t q8_bytes = nb * 34;
        void *q8_data = calloc(1, q8_bytes);
        quantize_row_q8_0_ref(src, q8_data, k);

        float deq_q8[256];
        dequantize_row_q8_0(q8_data, deq_q8, k);

        // f32 reference dot: dequant(q4) * dequant(q8)
        float ref_dot = 0.0f;
        for (int i = 0; i < k; i++) ref_dot += deq[i] * deq_q8[i];

        // ggml's own kernel dot (the oracle)
        float ggml_dot = 0.0f;
        ggml_vec_dot_q4_0_q8_0_generic(k, &ggml_dot, sizeof(float), q4_data, 18, q8_data, 34, 1);
        // Q8_0 x Q8_0 (same activation set against a Q8_0 weight row)
        void *q8_w = calloc(1, q8_bytes);
        quantize_row_q8_0_ref(src, q8_w, k);
        float ggml_dot_q8 = 0.0f;
        ggml_vec_dot_q8_0_q8_0_generic(k, &ggml_dot_q8, sizeof(float), q8_w, 34, q8_data, 34, 1);

        write_file("q4_0_src.bin", src, k * sizeof(float));
        write_file("q4_0_quantized.bin", q4_data, q4_bytes);
        write_file("q4_0_dequantized.bin", deq, k * sizeof(float));
        write_file("q4_0_q8_0_activations.bin", q8_data, q8_bytes);
        write_file("q4_0_ggml_dot.bin", &ggml_dot, sizeof(float));
        write_file("q8_0_quantized.bin", q8_w, q8_bytes);
        write_file("q8_0_ggml_dot.bin", &ggml_dot_q8, sizeof(float));
        printf("  Q4_0 ggml_dot = %.6f (ref_dot %.6f); Q8_0 ggml_dot = %.6f\n", ggml_dot, ref_dot, ggml_dot_q8);

        free(q4_data); free(q8_data); free(q8_w);
    }

    // -- Q8_1 (activation format for Q4_1/Q5_1) -------------------------
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 7);

        int nb = k / 32;
        size_t q8_1_bytes = nb * 36;
        void *q8_1_data = calloc(1, q8_1_bytes);
        quantize_row_q8_1_ref(src, q8_1_data, k);

        write_file("q8_1_src.bin", src, k * sizeof(float));
        write_file("q8_1_quantized.bin", q8_1_data, q8_1_bytes);
        printf("  Q8_1 written\n");

        free(q8_1_data);
    }

    // -- Q4_K -----------------------------------------------------------
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 17);

        size_t q4k_bytes = 144;
        void *q4k_data = calloc(1, q4k_bytes);
        quantize_row_q4_K_ref(src, q4k_data, k);

        float deq[256];
        dequantize_row_q4_K(q4k_data, deq, k);

        size_t q8k_bytes = 292;
        void *q8k_data = calloc(1, q8k_bytes);
        quantize_row_q8_K_ref(src, q8k_data, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q4_K_q8_K_generic(k, &ggml_dot, sizeof(float), q4k_data, 144, q8k_data, 292, 1);

        write_file("q4k_src.bin", src, k * sizeof(float));
        write_file("q4k_quantized.bin", q4k_data, q4k_bytes);
        write_file("q4k_dequantized.bin", deq, k * sizeof(float));
        write_file("q4k_q8k_activations.bin", q8k_data, q8k_bytes);
        write_file("q4k_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q4_K ggml_dot = %.6f\n", ggml_dot);

        float dot = 0.0f;
        ggml_vec_dot_q4_K_q8_K(k, &dot, sizeof(float), q4k_data, q4k_bytes, q8k_data, q8k_bytes, 1);
        write_file("q4k_dot_result.bin", &dot, sizeof(float));
        printf("  Q4_K written (dot = %.6f)\n", dot);

        free(q4k_data); free(q8k_data);
    }

    // -- Q6_K -----------------------------------------------------------
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 99);

        size_t q6k_bytes = 210;
        void *q6k_data = calloc(1, q6k_bytes);
        quantize_row_q6_K_ref(src, q6k_data, k);

        float deq[256];
        dequantize_row_q6_K(q6k_data, deq, k);

        size_t q8k_bytes = 292;
        void *q8k_data = calloc(1, q8k_bytes);
        quantize_row_q8_K_ref(src, q8k_data, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q6_K_q8_K_generic(k, &ggml_dot, sizeof(float), q6k_data, 210, q8k_data, 292, 1);

        write_file("q6k_src.bin", src, k * sizeof(float));
        write_file("q6k_quantized.bin", q6k_data, q6k_bytes);
        write_file("q6k_dequantized.bin", deq, k * sizeof(float));
        write_file("q6k_q8k_activations.bin", q8k_data, q8k_bytes);
        write_file("q6k_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q6_K ggml_dot = %.6f\n", ggml_dot);

        float dot = 0.0f;
        ggml_vec_dot_q6_K_q8_K(k, &dot, sizeof(float), q6k_data, q6k_bytes, q8k_data, q8k_bytes, 1);
        write_file("q6k_dot_result.bin", &dot, sizeof(float));
        printf("  Q6_K written (dot = %.6f)\n", dot);

        free(q6k_data); free(q8k_data);
    }

    // -- Q5_K -----------------------------------------------------------
    // 5-bit K-quant: 8 sub-blocks of 32; block = 176 bytes (QK_K = 256).
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 23);

        size_t q5k_bytes = 176;
        void *q5k_data = calloc(1, q5k_bytes);
        quantize_row_q5_K_ref(src, q5k_data, k);

        float deq[256];
        dequantize_row_q5_K(q5k_data, deq, k);

        size_t q8k_bytes = 292;
        void *q8k_data = calloc(1, q8k_bytes);
        quantize_row_q8_K_ref(src, q8k_data, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q5_K_q8_K_generic(k, &ggml_dot, sizeof(float), q5k_data, 176, q8k_data, 292, 1);

        write_file("q5k_src.bin", src, k * sizeof(float));
        write_file("q5k_quantized.bin", q5k_data, q5k_bytes);
        write_file("q5k_dequantized.bin", deq, k * sizeof(float));
        write_file("q5k_q8k_activations.bin", q8k_data, q8k_bytes);
        write_file("q5k_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q5_K ggml_dot = %.6f\n", ggml_dot);

        free(q5k_data); free(q8k_data);
    }

    // -- Q2_K -----------------------------------------------------------
    // 2-bit K-quant: 16 sub-blocks of 16; block = 84 bytes (QK_K = 256).
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 31);

        size_t q2k_bytes = 84;
        void *q2k_data = calloc(1, q2k_bytes);
        quantize_row_q2_K_ref(src, q2k_data, k);

        float deq[256];
        dequantize_row_q2_K(q2k_data, deq, k);

        size_t q8k_bytes = 292;
        void *q8k_data = calloc(1, q8k_bytes);
        quantize_row_q8_K_ref(src, q8k_data, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q2_K_q8_K_generic(k, &ggml_dot, sizeof(float), q2k_data, 84, q8k_data, 292, 1);

        write_file("q2k_src.bin", src, k * sizeof(float));
        write_file("q2k_quantized.bin", q2k_data, q2k_bytes);
        write_file("q2k_dequantized.bin", deq, k * sizeof(float));
        write_file("q2k_q8k_activations.bin", q8k_data, q8k_bytes);
        write_file("q2k_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q2_K ggml_dot = %.6f\n", ggml_dot);

        free(q2k_data); free(q8k_data);
    }

    // -- Q3_K -----------------------------------------------------------
    // 3-bit K-quant: 16 sub-blocks of 16; block = 110 bytes (QK_K = 256).
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 47);

        size_t q3k_bytes = 110;
        void *q3k_data = calloc(1, q3k_bytes);
        quantize_row_q3_K_ref(src, q3k_data, k);

        float deq[256];
        dequantize_row_q3_K(q3k_data, deq, k);

        size_t q8k_bytes = 292;
        void *q8k_data = calloc(1, q8k_bytes);
        quantize_row_q8_K_ref(src, q8k_data, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q3_K_q8_K_generic(k, &ggml_dot, sizeof(float), q3k_data, 110, q8k_data, 292, 1);

        write_file("q3k_src.bin", src, k * sizeof(float));
        write_file("q3k_quantized.bin", q3k_data, q3k_bytes);
        write_file("q3k_dequantized.bin", deq, k * sizeof(float));
        write_file("q3k_q8k_activations.bin", q8k_data, q8k_bytes);
        write_file("q3k_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q3_K ggml_dot = %.6f\n", ggml_dot);

        free(q3k_data); free(q8k_data);
    }

    // -- Ternary quants (wave-1 step 3 oracle extension) -----------------
    // Upstream Q2_0: QK=64, 18 B/block ({ f16 d; u8 qs[16] }, d FIRST).
    // Values are (code-1)*d with code = 2 bits/element, x Q8_0 activations.
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 61);

        size_t q2_0_bytes = (k / 64) * 18;
        void *q2_0_data = calloc(1, q2_0_bytes);
        quantize_row_q2_0_ref(src, q2_0_data, k);

        float deq[256];
        dequantize_row_q2_0(q2_0_data, deq, k);

        size_t q8_bytes = (k / 32) * 34;
        void *q8_data = calloc(1, q8_bytes);
        quantize_row_q8_0_ref(src, q8_data, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q2_0_q8_0_generic(k, &ggml_dot, sizeof(float), q2_0_data, 18, q8_data, 34, 1);

        write_file("q2_0_src.bin", src, k * sizeof(float));
        write_file("q2_0_quantized.bin", q2_0_data, q2_0_bytes);
        write_file("q2_0_dequantized.bin", deq, k * sizeof(float));
        write_file("q2_0_q8_0_activations.bin", q8_data, q8_bytes);
        write_file("q2_0_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q2_0 ggml_dot = %.6f\n", ggml_dot);

        free(q2_0_data); free(q8_data);
    }

    // -- TQ2_0: QK_K=256, 66 B/block ({ u8 qs[64]; f16 d }, d LAST).
    // 2 bits/trit, byte m of each 32-byte group holds elements m + n*32
    // (bit-pair n). x Q8_K activations.
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 71);

        size_t tq2_0_bytes = 66;
        void *tq2_0_data = calloc(1, tq2_0_bytes);
        quantize_row_tq2_0_ref(src, tq2_0_data, k);

        float deq[256];
        dequantize_row_tq2_0(tq2_0_data, deq, k);

        size_t q8k_bytes = 292;
        void *q8k_data = calloc(1, q8k_bytes);
        quantize_row_q8_K_ref(src, q8k_data, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_tq2_0_q8_K_generic(k, &ggml_dot, sizeof(float), tq2_0_data, 66, q8k_data, 292, 1);

        write_file("tq2_0_src.bin", src, k * sizeof(float));
        write_file("tq2_0_quantized.bin", tq2_0_data, tq2_0_bytes);
        write_file("tq2_0_dequantized.bin", deq, k * sizeof(float));
        write_file("tq2_0_q8k_activations.bin", q8k_data, q8k_bytes);
        write_file("tq2_0_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  TQ2_0 ggml_dot = %.6f\n", ggml_dot);

        free(tq2_0_data); free(q8k_data);
    }

    // -- TQ1_0: QK_K=256, 54 B/block ({ u8 qs[48]; u8 qh[4]; f16 d }).
    // 5 trits/byte (qs) + 4 trits/byte (qh), base-3 with the 243->256
    // fixed-point scaling; the decode is the pow3 cascade. x Q8_K.
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 83);

        size_t tq1_0_bytes = 54;
        void *tq1_0_data = calloc(1, tq1_0_bytes);
        quantize_row_tq1_0_ref(src, tq1_0_data, k);

        float deq[256];
        dequantize_row_tq1_0(tq1_0_data, deq, k);

        size_t q8k_bytes = 292;
        void *q8k_data = calloc(1, q8k_bytes);
        quantize_row_q8_K_ref(src, q8k_data, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_tq1_0_q8_K_generic(k, &ggml_dot, sizeof(float), tq1_0_data, 54, q8k_data, 292, 1);

        write_file("tq1_0_src.bin", src, k * sizeof(float));
        write_file("tq1_0_quantized.bin", tq1_0_data, tq1_0_bytes);
        write_file("tq1_0_dequantized.bin", deq, k * sizeof(float));
        write_file("tq1_0_q8k_activations.bin", q8k_data, q8k_bytes);
        write_file("tq1_0_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  TQ1_0 ggml_dot = %.6f\n", ggml_dot);

        free(tq1_0_data); free(q8k_data);
    }

    // -- Legacy scalar-only basic quants (wave-1 step 4) -------------------
    // Q4_1: QK=32, 20 B/block ({ f16 d; f16 m; u8 qs[16] }); x Q8_1 acts.
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 37);

        int nb = k / 32;
        size_t w_bytes = nb * 20, a_bytes = nb * 36;
        void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
        quantize_row_q4_1_ref(src, w, k);
        quantize_row_q8_1_ref(src, a, k);

        float deq[256];
        dequantize_row_q4_1(w, deq, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q4_1_q8_1_generic(k, &ggml_dot, sizeof(float), w, 20, a, 36, 1);

        write_file("q4_1_src.bin", src, k * sizeof(float));
        write_file("q4_1_quantized.bin", w, w_bytes);
        write_file("q4_1_dequantized.bin", deq, k * sizeof(float));
        write_file("q4_1_q8_1_activations.bin", a, a_bytes);
        write_file("q4_1_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q4_1 ggml_dot = %.6f\n", ggml_dot);

        free(w); free(a);
    }

    // Q5_0: QK=32, 22 B/block ({ f16 d; u8 qh[4]; u8 qs[16] }); x Q8_0.
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 53);

        int nb = k / 32;
        size_t w_bytes = nb * 22, a_bytes = nb * 34;
        void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
        quantize_row_q5_0_ref(src, w, k);
        quantize_row_q8_0_ref(src, a, k);

        float deq[256];
        dequantize_row_q5_0(w, deq, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q5_0_q8_0_generic(k, &ggml_dot, sizeof(float), w, 22, a, 34, 1);

        write_file("q5_0_src.bin", src, k * sizeof(float));
        write_file("q5_0_quantized.bin", w, w_bytes);
        write_file("q5_0_dequantized.bin", deq, k * sizeof(float));
        write_file("q5_0_q8_0_activations.bin", a, a_bytes);
        write_file("q5_0_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q5_0 ggml_dot = %.6f\n", ggml_dot);

        free(w); free(a);
    }

    // Q5_1: QK=32, 24 B/block ({ f16 d; f16 m; u8 qh[4]; u8 qs[16] }); x Q8_1.
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 67);

        int nb = k / 32;
        size_t w_bytes = nb * 24, a_bytes = nb * 36;
        void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
        quantize_row_q5_1_ref(src, w, k);
        quantize_row_q8_1_ref(src, a, k);

        float deq[256];
        dequantize_row_q5_1(w, deq, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_q5_1_q8_1_generic(k, &ggml_dot, sizeof(float), w, 24, a, 36, 1);

        write_file("q5_1_src.bin", src, k * sizeof(float));
        write_file("q5_1_quantized.bin", w, w_bytes);
        write_file("q5_1_dequantized.bin", deq, k * sizeof(float));
        write_file("q5_1_q8_1_activations.bin", a, a_bytes);
        write_file("q5_1_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  Q5_1 ggml_dot = %.6f\n", ggml_dot);

        free(w); free(a);
    }

    // -- Micro-FP formats (wave-1 step 4; layouts verified byte-level vs
    // ggml-common.h: BlockMxfp4 == block_mxfp4, BlockNvfp4 == block_nvfp4.
    // NOTE type-id 39 is I2S here vs mxfp4 upstream -- a LOADER concern,
    // not the oracle's; the vectors key by file name, not by id.
    {
        // MXFP4: QK=32, 17 B/block ({ u8 e E8M0; u8 qs[16] E2M1 nibble-packed,
        // lo = element j, hi = element j+16 }); x Q8_0.
        const int k = 256;
        float src[256];
        gen_activations(src, k, 109);

        int nb = k / 32;
        size_t w_bytes = nb * 17, a_bytes = nb * 34;
        void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
        quantize_row_mxfp4_ref(src, w, k);
        quantize_row_q8_0_ref(src, a, k);

        float deq[256];
        dequantize_row_mxfp4(w, deq, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_mxfp4_q8_0_generic(k, &ggml_dot, sizeof(float), w, 17, a, 34, 1);

        write_file("mxfp4_src.bin", src, k * sizeof(float));
        write_file("mxfp4_quantized.bin", w, w_bytes);
        write_file("mxfp4_dequantized.bin", deq, k * sizeof(float));
        write_file("mxfp4_q8_0_activations.bin", a, a_bytes);
        write_file("mxfp4_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  MXFP4 ggml_dot = %.6f\n", ggml_dot);

        free(w); free(a);
    }
    {
        // NVFP4: QK=64, 36 B/block ({ u8 d[4] UE4M3 per-16 sub-block scales;
        // u8 qs[32] }); two Q8_0 activation blocks per weight block.
        const int k = 256;
        float src[256];
        gen_activations(src, k, 127);

        int nb = k / 64;
        size_t w_bytes = nb * 36, a_bytes = (k / 32) * 34;
        void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
        quantize_row_nvfp4_ref(src, w, k);
        quantize_row_q8_0_ref(src, a, k);

        float deq[256];
        dequantize_row_nvfp4(w, deq, k);

        float ggml_dot = 0.0f;
        ggml_vec_dot_nvfp4_q8_0_generic(k, &ggml_dot, sizeof(float), w, 36, a, 34, 1);

        write_file("nvfp4_src.bin", src, k * sizeof(float));
        write_file("nvfp4_quantized.bin", w, w_bytes);
        write_file("nvfp4_dequantized.bin", deq, k * sizeof(float));
        write_file("nvfp4_q8_0_activations.bin", a, a_bytes);
        write_file("nvfp4_ggml_dot.bin", &ggml_dot, sizeof(float));
        printf("  NVFP4 ggml_dot = %.6f\n", ggml_dot);

        free(w); free(a);
    }

    // -- Multi-block arms (k = 1024; catches block-stride bugs) ---------
    {
        const int k = 1024;
        // the iq2_xxs/iq2_xs quantize entries REQUIRE an imatrix at this
        // pin (GGML_ASSERT(quant_weights)); the all-ones identity matrix
        // is the standard no-imatrix stand-in upstream's own callers use
        float imatrix[1024];
        for (int i = 0; i < 1024; i++) imatrix[i] = 1.0f;
        float src[1024], act[1024];
        gen_activations(src, k, 101);
        gen_activations(act, k, 202);

        // Q4_K x Q8_K, 4 blocks
        {
            size_t w_bytes = 4 * 144, a_bytes = 4 * 292;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q4_K_ref(src, w, k);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q4_K_q8_K_generic(k, &dot, sizeof(float), w, 144, a, 292, 1);
            write_file("q4k_mb_weights.bin", w, w_bytes);
            write_file("q4k_mb_activations.bin", a, a_bytes);
            write_file("q4k_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q4_K mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q6_K x Q8_K, 4 blocks
        {
            size_t w_bytes = 4 * 210, a_bytes = 4 * 292;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q6_K_ref(src, w, k);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q6_K_q8_K_generic(k, &dot, sizeof(float), w, 210, a, 292, 1);
            write_file("q6k_mb_weights.bin", w, w_bytes);
            write_file("q6k_mb_activations.bin", a, a_bytes);
            write_file("q6k_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q6_K mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q5_K x Q8_K, 4 blocks
        {
            size_t w_bytes = 4 * 176, a_bytes = 4 * 292;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q5_K_ref(src, w, k);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q5_K_q8_K_generic(k, &dot, sizeof(float), w, 176, a, 292, 1);
            write_file("q5k_mb_weights.bin", w, w_bytes);
            write_file("q5k_mb_activations.bin", a, a_bytes);
            write_file("q5k_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q5_K mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q2_K x Q8_K, 4 blocks (the #47 close-out's last recorded
        // residual: the q2k/q3k mb-vector oracle gap, closed with the
        // same seeds/src/act pair every other mb arm rides)
        {
            size_t w_bytes = 4 * 84, a_bytes = 4 * 292;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q2_K_ref(src, w, k);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q2_K_q8_K_generic(k, &dot, sizeof(float), w, 84, a, 292, 1);
            write_file("q2k_mb_weights.bin", w, w_bytes);
            write_file("q2k_mb_activations.bin", a, a_bytes);
            write_file("q2k_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q2_K mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q3_K x Q8_K, 4 blocks
        {
            size_t w_bytes = 4 * 110, a_bytes = 4 * 292;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q3_K_ref(src, w, k);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q3_K_q8_K_generic(k, &dot, sizeof(float), w, 110, a, 292, 1);
            write_file("q3k_mb_weights.bin", w, w_bytes);
            write_file("q3k_mb_activations.bin", a, a_bytes);
            write_file("q3k_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q3_K mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q4_0 x Q8_0, 32 blocks
        {
            size_t w_bytes = 32 * 18, a_bytes = 32 * 34;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q4_0_ref(src, w, k);
            quantize_row_q8_0_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q4_0_q8_0_generic(k, &dot, sizeof(float), w, 18, a, 34, 1);
            write_file("q4_0_mb_weights.bin", w, w_bytes);
            write_file("q4_0_mb_activations.bin", a, a_bytes);
            write_file("q4_0_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q4_0 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q2_0 x Q8_0, 16 blocks
        {
            size_t w_bytes = 16 * 18, a_bytes = 32 * 34;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q2_0_ref(src, w, k);
            quantize_row_q8_0_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q2_0_q8_0_generic(k, &dot, sizeof(float), w, 18, a, 34, 1);
            write_file("q2_0_mb_weights.bin", w, w_bytes);
            write_file("q2_0_mb_activations.bin", a, a_bytes);
            write_file("q2_0_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q2_0 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // TQ2_0 x Q8_K, 4 blocks
        {
            size_t w_bytes = 4 * 66, a_bytes = 4 * 292;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_tq2_0_ref(src, w, k);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_tq2_0_q8_K_generic(k, &dot, sizeof(float), w, 66, a, 292, 1);
            write_file("tq2_0_mb_weights.bin", w, w_bytes);
            write_file("tq2_0_mb_activations.bin", a, a_bytes);
            write_file("tq2_0_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  TQ2_0 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // TQ1_0 x Q8_K, 4 blocks
        {
            size_t w_bytes = 4 * 54, a_bytes = 4 * 292;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_tq1_0_ref(src, w, k);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_tq1_0_q8_K_generic(k, &dot, sizeof(float), w, 54, a, 292, 1);
            write_file("tq1_0_mb_weights.bin", w, w_bytes);
            write_file("tq1_0_mb_activations.bin", a, a_bytes);
            write_file("tq1_0_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  TQ1_0 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q4_1 x Q8_1, 32 blocks (wave-1 step 4)
        {
            size_t w_bytes = 32 * 20, a_bytes = 32 * 36;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q4_1_ref(src, w, k);
            quantize_row_q8_1_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q4_1_q8_1_generic(k, &dot, sizeof(float), w, 20, a, 36, 1);
            write_file("q4_1_mb_weights.bin", w, w_bytes);
            write_file("q4_1_mb_activations.bin", a, a_bytes);
            write_file("q4_1_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q4_1 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q5_0 x Q8_0, 32 blocks
        {
            size_t w_bytes = 32 * 22, a_bytes = 32 * 34;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q5_0_ref(src, w, k);
            quantize_row_q8_0_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q5_0_q8_0_generic(k, &dot, sizeof(float), w, 22, a, 34, 1);
            write_file("q5_0_mb_weights.bin", w, w_bytes);
            write_file("q5_0_mb_activations.bin", a, a_bytes);
            write_file("q5_0_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q5_0 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // Q5_1 x Q8_1, 32 blocks
        {
            size_t w_bytes = 32 * 24, a_bytes = 32 * 36;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_q5_1_ref(src, w, k);
            quantize_row_q8_1_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_q5_1_q8_1_generic(k, &dot, sizeof(float), w, 24, a, 36, 1);
            write_file("q5_1_mb_weights.bin", w, w_bytes);
            write_file("q5_1_mb_activations.bin", a, a_bytes);
            write_file("q5_1_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  Q5_1 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // MXFP4 x Q8_0, 32 blocks
        {
            size_t w_bytes = 32 * 17, a_bytes = 32 * 34;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_mxfp4_ref(src, w, k);
            quantize_row_q8_0_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_mxfp4_q8_0_generic(k, &dot, sizeof(float), w, 17, a, 34, 1);
            write_file("mxfp4_mb_weights.bin", w, w_bytes);
            write_file("mxfp4_mb_activations.bin", a, a_bytes);
            write_file("mxfp4_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  MXFP4 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // NVFP4 x Q8_0, 16 blocks (two Q8_0 act blocks per weight block)
        {
            size_t w_bytes = 16 * 36, a_bytes = 32 * 34;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_nvfp4_ref(src, w, k);
            quantize_row_q8_0_ref(act, a, k);
            float dot = 0.0f;
            ggml_vec_dot_nvfp4_q8_0_generic(k, &dot, sizeof(float), w, 36, a, 34, 1);
            write_file("nvfp4_mb_weights.bin", w, w_bytes);
            write_file("nvfp4_mb_activations.bin", a, a_bytes);
            write_file("nvfp4_mb_ggml_dot.bin", &dot, sizeof(float));
            printf("  NVFP4 mb ggml_dot = %.6f\n", dot);
            free(w); free(a);
        }
        // IQ4_NL x Q8_0, 32 blocks (the decode/SIMD leg: the multi-block
        // dot arms catch block-stride + accumulator-chain bugs; both the
        // generic and the arch value are dumped per the single-block
        // contract).
        {
            size_t w_bytes = 32 * 18, a_bytes = 32 * 34;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_iq4_nl_ref(src, w, k);
            quantize_row_q8_0_ref(act, a, k);
            float dot = 0.0f, dot_arch = 0.0f;
            ggml_vec_dot_iq4_nl_q8_0_generic(k, &dot, sizeof(float), w, 18, a, 34, 1);
            ggml_vec_dot_iq4_nl_q8_0(k, &dot_arch, sizeof(float), w, 18, a, 34, 1);
            write_file("iq4nl_mb_weights.bin", w, w_bytes);
            write_file("iq4nl_mb_activations.bin", a, a_bytes);
            write_file("iq4nl_mb_ggml_dot.bin", &dot, sizeof(float));
            write_file("iq4nl_mb_ggml_avx_dot.bin", &dot_arch, sizeof(float));
            printf("  IQ4_NL mb ggml_dot = %.6f (generic) / %.6f (arch)\n", dot, dot_arch);
            free(w); free(a);
        }
        // IQ4_XS x Q8_K, 4 blocks
        {
            size_t w_bytes = 4 * 136, a_bytes = 4 * 292;
            void *w = calloc(1, w_bytes), *a = calloc(1, a_bytes);
            quantize_row_iq4_xs_ref(src, w, k);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f, dot_arch = 0.0f;
            ggml_vec_dot_iq4_xs_q8_K_generic(k, &dot, sizeof(float), w, 136, a, 292, 1);
            ggml_vec_dot_iq4_xs_q8_K(k, &dot_arch, sizeof(float), w, 136, a, 292, 1);
            write_file("iq4xs_mb_weights.bin", w, w_bytes);
            write_file("iq4xs_mb_activations.bin", a, a_bytes);
            write_file("iq4xs_mb_ggml_dot.bin", &dot, sizeof(float));
            write_file("iq4xs_mb_ggml_avx_dot.bin", &dot_arch, sizeof(float));
            printf("  IQ4_XS mb ggml_dot = %.6f (generic) / %.6f (arch)\n", dot, dot_arch);
            free(w); free(a);
        }
        // IQ-3 (2026-12-22): the grid-family DOT vectors -- one 4-block
        // arm per format, both inputs + BOTH ggml dot forms dumped (the
        // iq4xs_mb pattern). These close the REGISTRY-row oracle gap that
        // let the vec_dot_iq2_xxs_q8_k aux8 bug live undetected. WEIGHTS
        // are the IQ-0 section's deterministic hand-built payloads (the
        // pin's iq2 quantize grid-search ABORTS on generator data -- the
        // 'Oops: found point not on grid' GGML_ABORT, the fragility the
        // IQ-0 dequant section avoided; the dot oracle is byte-driven so
        // quantize realism is irrelevant). ACTIVATIONS ride the exported
        // quantize_row_q8_K_ref on the same src.
        {
            // layouts byte-identical to ggml-common.h (the IQ-0 section's
            // static-asserted pattern, extended to 4 blocks)
            typedef struct { uint16_t d; uint16_t qs[32]; } P_iq2xxs;
            typedef struct { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; } P_iq2xs;
            typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; } P_iq2s;
            typedef struct { uint16_t d; uint8_t qs[96]; } P_iq3xxs;
            typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; } P_iq3s;

            P_iq2xxs w2xxs[4]; P_iq2xs w2xs[4]; P_iq2s w2s[4]; P_iq3xxs w3xxs[4]; P_iq3s w3s[4];
            memset(w2xxs, 0, sizeof(w2xxs)); memset(w2xs, 0, sizeof(w2xs));
            memset(w2s, 0, sizeof(w2s)); memset(w3xxs, 0, sizeof(w3xxs)); memset(w3s, 0, sizeof(w3s));
            for (int j = 0; j < 4; j++) {
                w2xxs[j].d = ggml_fp32_to_fp16(0.25f + 0.125f * j);
                w2xs[j].d  = ggml_fp32_to_fp16(0.25f + 0.125f * j);
                w2s[j].d   = ggml_fp32_to_fp16(0.25f + 0.125f * j);
                w3xxs[j].d = ggml_fp32_to_fp16(0.25f + 0.125f * j);
                w3s[j].d   = ggml_fp32_to_fp16(0.25f + 0.125f * j);
                for (int i = 0; i < 32; i++) {
                    w2xxs[j].qs[i] = (uint16_t)((17 * i + 53 * j) * (i + 1) + j);
                    w2xs[j].qs[i]  = (uint16_t)((29 * i + 91 * j) * (i + 3) + 5 * j);
                }
                for (int i = 0; i < 64; i++) {
                    w2s[j].qs[i]   = (uint8_t)(i * 43 + 7 * j + i / 3);
                    w3s[j].qs[i]   = (uint8_t)(i * 59 + 13 * j + i / 5);
                }
                for (int i = 0; i < 96; i++) {
                    w3xxs[j].qs[i] = (uint8_t)(i * 31 + 11 * j + i / 7);
                }
                for (int i = 0; i < 8; i++) {
                    w2xs[j].scales[i] = (uint8_t)(i * 29 + 5 * j);
                    w2s[j].scales[i]  = (uint8_t)(i * 37 + 3 * j);
                    w2s[j].qh[i]      = (uint8_t)(i * 71 + 17 * j);
                    w3s[j].qh[i]      = (uint8_t)(i * 83 + 19 * j);
                }
                for (int i = 0; i < 32; i++) {
                    w3s[j].signs[i] = (uint8_t)(i * 61 + 23 * j);
                }
                for (int i = 0; i < 4; i++) {
                    w3s[j].scales[i] = (uint8_t)(i * 67 + 29 * j);
                }
            }

            size_t a_bytes = 4 * 292;
            void *a = calloc(1, a_bytes);
            quantize_row_q8_K_ref(act, a, k);
            float dot = 0.0f, dot_arch = 0.0f;

            ggml_vec_dot_iq2_xxs_q8_K_generic(k, &dot, sizeof(float), w2xxs, 66, a, 292, 1);
            ggml_vec_dot_iq2_xxs_q8_K(k, &dot_arch, sizeof(float), w2xxs, 66, a, 292, 1);
            write_file("iq2xxs_mb_weights.bin", w2xxs, sizeof(w2xxs));
            write_file("iq2xxs_mb_activations.bin", a, a_bytes);
            write_file("iq2xxs_mb_ggml_dot.bin", &dot, sizeof(float));
            write_file("iq2xxs_mb_ggml_avx_dot.bin", &dot_arch, sizeof(float));
            printf("  IQ2_XXS mb ggml_dot = %.6f (generic) / %.6f (arch)\n", dot, dot_arch);

            dot = 0.0f; dot_arch = 0.0f;
            ggml_vec_dot_iq2_xs_q8_K_generic(k, &dot, sizeof(float), w2xs, 74, a, 292, 1);
            ggml_vec_dot_iq2_xs_q8_K(k, &dot_arch, sizeof(float), w2xs, 74, a, 292, 1);
            write_file("iq2xs_mb_weights.bin", w2xs, sizeof(w2xs));
            write_file("iq2xs_mb_activations.bin", a, a_bytes);
            write_file("iq2xs_mb_ggml_dot.bin", &dot, sizeof(float));
            write_file("iq2xs_mb_ggml_avx_dot.bin", &dot_arch, sizeof(float));
            printf("  IQ2_XS mb ggml_dot = %.6f (generic) / %.6f (arch)\n", dot, dot_arch);

            dot = 0.0f; dot_arch = 0.0f;
            ggml_vec_dot_iq2_s_q8_K_generic(k, &dot, sizeof(float), w2s, 82, a, 292, 1);
            ggml_vec_dot_iq2_s_q8_K(k, &dot_arch, sizeof(float), w2s, 82, a, 292, 1);
            write_file("iq2s_mb_weights.bin", w2s, sizeof(w2s));
            write_file("iq2s_mb_activations.bin", a, a_bytes);
            write_file("iq2s_mb_ggml_dot.bin", &dot, sizeof(float));
            write_file("iq2s_mb_ggml_avx_dot.bin", &dot_arch, sizeof(float));
            printf("  IQ2_S mb ggml_dot = %.6f (generic) / %.6f (arch)\n", dot, dot_arch);

            dot = 0.0f; dot_arch = 0.0f;
            ggml_vec_dot_iq3_xxs_q8_K_generic(k, &dot, sizeof(float), w3xxs, 98, a, 292, 1);
            ggml_vec_dot_iq3_xxs_q8_K(k, &dot_arch, sizeof(float), w3xxs, 98, a, 292, 1);
            write_file("iq3xxs_mb_weights.bin", w3xxs, sizeof(w3xxs));
            write_file("iq3xxs_mb_activations.bin", a, a_bytes);
            write_file("iq3xxs_mb_ggml_dot.bin", &dot, sizeof(float));
            write_file("iq3xxs_mb_ggml_avx_dot.bin", &dot_arch, sizeof(float));
            printf("  IQ3_XXS mb ggml_dot = %.6f (generic) / %.6f (arch)\n", dot, dot_arch);

            dot = 0.0f; dot_arch = 0.0f;
            ggml_vec_dot_iq3_s_q8_K_generic(k, &dot, sizeof(float), w3s, 110, a, 292, 1);
            ggml_vec_dot_iq3_s_q8_K(k, &dot_arch, sizeof(float), w3s, 110, a, 292, 1);
            write_file("iq3s_mb_weights.bin", w3s, sizeof(w3s));
            write_file("iq3s_mb_activations.bin", a, a_bytes);
            write_file("iq3s_mb_ggml_dot.bin", &dot, sizeof(float));
            write_file("iq3s_mb_ggml_avx_dot.bin", &dot_arch, sizeof(float));
            printf("  IQ3_S mb ggml_dot = %.6f (generic) / %.6f (arch)\n", dot, dot_arch);
            free(a);
        }
    }

    // -- IQ4_NL ---------------------------------------------------------
    // Non-linear 4-bit lookup table quantization, 32 elements per block.
    // Block layout: { ggml_half d; uint8_t qs[16]; } = 18 bytes.
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 13);

        // 256/32 = 8 blocks, 8 * 18 = 144 bytes
        const size_t iq4nl_bytes = 144;
        void *iq4nl_data = calloc(1, iq4nl_bytes);
        quantize_row_iq4_nl_ref(src, iq4nl_data, k);

        float deq[256];
        dequantize_row_iq4_nl(iq4nl_data, deq, k);

        // ggml's own kernel dots (the decode-leg oracle): the SCALAR
        // GENERIC (bit-exact admission for the Rust scalar registry arm)
        // and the ARCH arm (upstream's AVX2 fold on this pin build -- the
        // bit-exact fold pin for the Rust AVX2 kernel).
        size_t q8_bytes = 8 * 34;
        void *q8_data = calloc(1, q8_bytes);
        quantize_row_q8_0_ref(src, q8_data, k);
        float ggml_dot = 0.0f, ggml_dot_arch = 0.0f;
        ggml_vec_dot_iq4_nl_q8_0_generic(k, &ggml_dot, sizeof(float), iq4nl_data, 18, q8_data, 34, 1);
        ggml_vec_dot_iq4_nl_q8_0(k, &ggml_dot_arch, sizeof(float), iq4nl_data, 18, q8_data, 34, 1);

        write_file("iq4nl_src.bin", src, k * sizeof(float));
        write_file("iq4nl_quantized.bin", iq4nl_data, iq4nl_bytes);
        write_file("iq4nl_dequantized.bin", deq, k * sizeof(float));
        write_file("iq4nl_q8_0_activations.bin", q8_data, q8_bytes);
        write_file("iq4nl_ggml_dot.bin", &ggml_dot, sizeof(float));
        write_file("iq4nl_ggml_avx_dot.bin", &ggml_dot_arch, sizeof(float));
        printf("  IQ4_NL ggml_dot = %.6f (generic) / %.6f (arch)\n", ggml_dot, ggml_dot_arch);

        free(iq4nl_data); free(q8_data);
    }

    // -- IQ4_XS ---------------------------------------------------------
    // Cross-scale 4-bit quantization, 256 elements per block.
    // Block layout: { ggml_half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; }
    // = 2 + 2 + 4 + 128 = 136 bytes.
    {
        const int k = 256;
        float src[256];
        gen_activations(src, k, 77);

        // 256/256 = 1 block, 136 bytes
        const size_t iq4xs_bytes = 136;
        void *iq4xs_data = calloc(1, iq4xs_bytes);
        quantize_row_iq4_xs_ref(src, iq4xs_data, k);

        float deq[256];
        dequantize_row_iq4_xs(iq4xs_data, deq, k);

        // ggml's own kernel dots (the decode-leg oracle): scalar generic +
        // arch arm, same contract as the IQ4_NL section above.
        size_t q8k_bytes = 292;
        void *q8k_data = calloc(1, q8k_bytes);
        quantize_row_q8_K_ref(src, q8k_data, k);
        float ggml_dot = 0.0f, ggml_dot_arch = 0.0f;
        ggml_vec_dot_iq4_xs_q8_K_generic(k, &ggml_dot, sizeof(float), iq4xs_data, 136, q8k_data, 292, 1);
        ggml_vec_dot_iq4_xs_q8_K(k, &ggml_dot_arch, sizeof(float), iq4xs_data, 136, q8k_data, 292, 1);

        write_file("iq4xs_src.bin", src, k * sizeof(float));
        write_file("iq4xs_quantized.bin", iq4xs_data, iq4xs_bytes);
        write_file("iq4xs_dequantized.bin", deq, k * sizeof(float));
        write_file("iq4xs_q8k_activations.bin", q8k_data, q8k_bytes);
        write_file("iq4xs_ggml_dot.bin", &ggml_dot, sizeof(float));
        write_file("iq4xs_ggml_avx_dot.bin", &ggml_dot_arch, sizeof(float));
        printf("  IQ4_XS ggml_dot = %.6f (generic) / %.6f (arch)\n", ggml_dot, ggml_dot_arch);

        free(iq4xs_data); free(q8k_data);
    }

    // -- RoPE reference values -------------------------------------------
    // Standard NeoX-style RoPE: freq = pos / base^(2i/d), rotates pairs (x[i], x[i+d/2]).
    // These cos/sin values are the ground truth the Rust kernel must match.
    {
        const int n_pos = 8, head_dim = 64;
        const float base = 10000.0f;
        // cos and sin for each (pos, dim_pair) -- head_dim values per position
        float rope_cos[8 * 64], rope_sin[8 * 64];
        const int half_dim = head_dim / 2;
        for (int pos = 0; pos < n_pos; pos++) {
            for (int i = 0; i < half_dim; i++) {
                float theta = (float)pos / powf(base, 2.0f * (float)i / (float)head_dim);
                float c = cosf(theta), s = sinf(theta);
                rope_cos[pos * head_dim + i]            = c;
                rope_cos[pos * head_dim + i + half_dim] = c;
                rope_sin[pos * head_dim + i]            = s;
                rope_sin[pos * head_dim + i + half_dim] = s;
            }
        }
        write_file("rope_cos_ref.bin", rope_cos, sizeof(rope_cos));
        write_file("rope_sin_ref.bin", rope_sin, sizeof(rope_sin));
        printf("  RoPE reference (n_pos=%d, head_dim=%d, base=%.0f)\n", n_pos, head_dim, base);
    }

    // -- RoPE cache-init reference (SCAFFOLD SIMD R2) ---------------------
    // ggml's OWN rope_cache_init theta progression, transcribed from
    // ggml-cpu/ops.cpp (the pin 279ba5e9): theta starts at the position
    // and multiplies by theta_scale per pair (`theta *= theta_scale`),
    // ONE cosf/sinf per (pair, position) -- upstream computes this
    // per-position cache once and serves every head from it. This is a
    // DIFFERENT VALUE CLASS from the powf section above (progressive
    // multiplication rounds differently than per-pair powf); the armed
    // CpuRoPE arm is pinned BIT-EXACT against THESE vectors, while the
    // powf vectors above stay the reference for the bisected arm.
    //
    // Standard config: freq_scale=1, no freq_factors, ext_factor=0,
    // mscale=1 (rope_yarn degenerates to cosf(theta)/sinf(theta) -- the
    // ff division by 1.0f and the freq_scale multiply by 1.0f are exact
    // f32 identities, folded here with the arithmetic shown).
    {
        const int head_dim = 64;
        const float base = 10000.0f;
        // Positions spanning the serving domain: tiny through 256K
        // context (the class gap grows with the angle -- at pos<=7 it
        // is ~1e-6, at 4096+ it is unambiguous).
        const int n_pos = 8;
        const int positions_r2[8] = {0, 1, 7, 63, 512, 4096, 32768, 262144};
        float rope_cos[8 * 64], rope_sin[8 * 64];
        const int half_dim = head_dim / 2;
        // ops.cpp: const float theta_scale = powf(freq_base, -2.0f/n_dims);
        const float theta_scale = powf(base, -2.0f / (float)head_dim);
        for (int pi = 0; pi < n_pos; pi++) {
            // ggml_rope_cache_init: float theta = theta_base (= position);
            float theta = (float)positions_r2[pi];
            for (int i = 0; i < half_dim; i++) {
                // rope_yarn(theta/1.0f, 1.0f, ..., ext=0, mscale=1):
                //   cos_theta = cosf(theta) * 1.0f; sin likewise.
                float c = cosf(theta), s = sinf(theta);
                rope_cos[pi * head_dim + i]            = c;
                rope_cos[pi * head_dim + i + half_dim] = c;
                rope_sin[pi * head_dim + i]            = s;
                rope_sin[pi * head_dim + i + half_dim] = s;
                // ggml_rope_cache_init: theta *= theta_scale;
                theta *= theta_scale;
            }
        }
        write_file("rope_cache_init_cos_ref.bin", rope_cos, sizeof(rope_cos));
        write_file("rope_cache_init_sin_ref.bin", rope_sin, sizeof(rope_sin));
        printf("  RoPE cache-init reference (head_dim=%d, base=%.0f, positions 0..262144)\n",
               head_dim, base);
    }

    // -- IQ-0 (2026-12-10j): grid-family dequant vectors ------------------
    // Deterministic hand-built payloads (no imatrix needed -- dequant is a
    // pure function of the bytes) + ggml's own dequantize_row_* as the
    // oracle. These close the coverage hole that let the two in-tree
    // dequant translation bugs survive: until now NO C dequant vector
    // gated iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s.
    {
        // layouts byte-identical to ggml-common.h (naturally aligned, no
        // padding; pinned by the static asserts)
        typedef struct { uint16_t d; uint16_t qs[32]; } P_iq2xxs;
        typedef struct { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; } P_iq2xs;
        typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; } P_iq2s;
        typedef struct { uint16_t d; uint8_t qs[96]; } P_iq3xxs;
        typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; } P_iq3s;
        _Static_assert(sizeof(P_iq2xxs) == 66, "iq2_xxs block layout");
        _Static_assert(sizeof(P_iq2xs)  == 74, "iq2_xs block layout");
        _Static_assert(sizeof(P_iq2s)   == 82, "iq2_s block layout");
        _Static_assert(sizeof(P_iq3xxs) == 98, "iq3_xxs block layout");
        _Static_assert(sizeof(P_iq3s)   == 110, "iq3_s block layout");

        P_iq2xxs b2xxs[2]; P_iq2xs b2xs[2]; P_iq2s b2s[2]; P_iq3xxs b3xxs[2]; P_iq3s b3s[2];
        memset(b2xxs, 0, sizeof(b2xxs)); memset(b2xs, 0, sizeof(b2xs));
        memset(b2s, 0, sizeof(b2s)); memset(b3xxs, 0, sizeof(b3xxs)); memset(b3s, 0, sizeof(b3s));
        for (int j = 0; j < 2; j++) {
            b2xxs[j].d = ggml_fp32_to_fp16(0.5f + 0.25f * j);
            b2xs[j].d  = ggml_fp32_to_fp16(0.5f + 0.25f * j);
            b2s[j].d   = ggml_fp32_to_fp16(0.5f + 0.25f * j);
            b3xxs[j].d = ggml_fp32_to_fp16(0.5f + 0.25f * j);
            b3s[j].d   = ggml_fp32_to_fp16(0.5f + 0.25f * j);
            for (int i = 0; i < 32; i++) {
                b2xxs[j].qs[i] = (uint16_t)((17 * i + 53 * j) * (i + 1) + j);
                b2xs[j].qs[i]  = (uint16_t)((29 * i + 91 * j) * (i + 3) + 5 * j);
            }
            for (int i = 0; i < 64; i++) {
                b2s[j].qs[i]   = (uint8_t)(i * 43 + 7 * j + i / 3);
                b3s[j].qs[i]   = (uint8_t)(i * 59 + 13 * j + i / 5);
            }
            for (int i = 0; i < 96; i++) {
                b3xxs[j].qs[i] = (uint8_t)(i * 31 + 11 * j + i / 7);
            }
            for (int i = 0; i < 8; i++) {
                b2xs[j].scales[i] = (uint8_t)(i * 29 + 5 * j);
                b2s[j].scales[i]  = (uint8_t)(i * 37 + 3 * j);
                b2s[j].qh[i]      = (uint8_t)(i * 71 + 17 * j);
                b3s[j].qh[i]      = (uint8_t)(i * 83 + 19 * j);
            }
            for (int i = 0; i < 32; i++) {
                b3s[j].signs[i] = (uint8_t)(i * 61 + 23 * j);
            }
            for (int i = 0; i < 4; i++) {
                b3s[j].scales[i] = (uint8_t)(i * 67 + 29 * j);
            }
        }

        float deq[512];
        dequantize_row_iq2_xxs(b2xxs, deq, 512);
        write_file("iq2xxs_dq_quantized.bin", b2xxs, sizeof(b2xxs));
        write_file("iq2xxs_dq_dequantized.bin", deq, sizeof(deq));
        dequantize_row_iq2_xs(b2xs, deq, 512);
        write_file("iq2xs_dq_quantized.bin", b2xs, sizeof(b2xs));
        write_file("iq2xs_dq_dequantized.bin", deq, sizeof(deq));
        dequantize_row_iq2_s(b2s, deq, 512);
        write_file("iq2s_dq_quantized.bin", b2s, sizeof(b2s));
        write_file("iq2s_dq_dequantized.bin", deq, sizeof(deq));
        dequantize_row_iq3_xxs(b3xxs, deq, 512);
        write_file("iq3xxs_dq_quantized.bin", b3xxs, sizeof(b3xxs));
        write_file("iq3xxs_dq_dequantized.bin", deq, sizeof(deq));
        dequantize_row_iq3_s(b3s, deq, 512);
        write_file("iq3s_dq_quantized.bin", b3s, sizeof(b3s));
        write_file("iq3s_dq_dequantized.bin", deq, sizeof(deq));
        printf("  IQ grid-family dequant vectors (iq2xxs/iq2xs/iq2s/iq3xxs/iq3s) written\n");
    }

    // -- IQ-0: the C-TILED-OUTPUT probe -----------------------------------
    // A REAL ggml graph mul_mat(f32[16,256] x IQ4_XS[64,256]), computed
    // TWICE on identical inputs: GGML_CPU_TILED_MM=1 (the tiled path;
    // rows 16 >= 8 engages it) and =0 (the stock per-row vec_dot). The
    // pair dumps the TRUE measured band between the arms on real data and
    // guards upstream behavior drift on every re-pin. The weight payload
    // is the kernel-verify-maker-style deterministic pattern the Rust
    // side reproduces byte-for-byte (the consumer pins the dump).
    {
        typedef struct { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; }
            P_iq4xs;
        _Static_assert(sizeof(P_iq4xs) == 136, "iq4_xs block layout");
        const int K = 256, N = 64, M = 16;

        P_iq4xs w[N];
        float acts[M * K];
        for (int row = 0; row < N; row++) {
            uint8_t s = (uint8_t)(row * 7 + 13);
            w[row].d = ggml_fp32_to_fp16(0.01f + 0.001f * (float)(s % 40));
            w[row].scales_h = (uint16_t)((uint16_t)s * 3851u);
            for (int i = 0; i < 4; i++) {
                w[row].scales_l[i] = (uint8_t)((s * (uint8_t)(3 + 2 * i) + (uint8_t)i) & 0xffu);
            }
            for (int i = 0; i < 128; i++) {
                w[row].qs[i] = (uint8_t)(s + 29 * i);
            }
        }
        for (int row = 0; row < M; row++) {
            gen_activations(acts + row * K, K, 4242 + row);
        }

        // ggml's own dequant of the FULL weight matrix (the C-side anchor
        // for the Rust tile-unpack identity)
        float * wdq = malloc((size_t)N * K * sizeof(float));
        for (int row = 0; row < N; row++) {
            dequantize_row_iq4_xs(&w[row], wdq + (size_t)row * K, K);
        }

        write_file("iq4xs_tiled_weights.bin", w, sizeof(w));
        write_file("iq4xs_tiled_activations.bin", acts, sizeof(acts));
        write_file("iq4xs_tiled_weights_dequant.bin", wdq, (size_t)N * K * sizeof(float));

        // IQ-1: the EXACT q8_K wdata both graph arms consumed (the CPU
        // mul_mat driver's from_float = quantize_row_q8_K on the f32
        // acts). The Rust drivers can consume these bytes directly, so
        // the Rust-vs-C dst comparisons measure the MICROTILE folds
        // alone (no quantizer class), and a byte-exact consumer pins
        // our quantize_row_q8_k against ggml's.
        {
            typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } P_q8k;
            _Static_assert(sizeof(P_q8k) == 292, "q8_K block layout");
            P_q8k aq[M];
            for (int row = 0; row < M; row++) {
                quantize_row_q8_K(acts + (size_t)row * K, aq + row, K);
            }
            write_file("iq4xs_tiled_acts_q8k.bin", aq, sizeof(aq));
        }

        // the tiled gate caches on first use per process -> the two arms
        // must run in separate processes. fork BEFORE any graph compute;
        // the child's cached gate is unfired, so setenv=0 takes effect.
        // The switch is read via std::call_once, so a bare fork (no exec)
        // suffices; the parent keeps env-free state until its own compute.
        fflush(NULL);
        pid_t pid = fork();
        if (pid == 0) {
            // child: the tiled-OFF arm
            setenv("GGML_CPU_TILED_MM", "0", 1);
            float * dst = probe_compute_mul_mat(w, acts, N, K, M);
            if (!dst) _exit(2);
            write_file("iq4xs_tiled_dst_off.bin", dst, (size_t)M * N * sizeof(float));
            _exit(0);
        }
        int wst = 0;
        if (waitpid(pid, &wst, 0) < 0 || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) {
            fprintf(stderr, "tiled-OFF child failed (wst=%d)\n", wst);
            exit(1);
        }
        // parent: the tiled-ON arm (pinned explicitly -- never rely on the
        // upstream default)
        setenv("GGML_CPU_TILED_MM", "1", 1);
        float * dst = probe_compute_mul_mat(w, acts, N, K, M);
        if (!dst) {
            fprintf(stderr, "tiled-ON compute failed\n");
            exit(1);
        }
        write_file("iq4xs_tiled_dst_on.bin", dst, (size_t)M * N * sizeof(float));
        free(dst);
        free(wdq);
        printf("  IQ4_XS tiled-output probe written (weights/activations/dequant + dst ON/OFF pair)\n");
    }

    // -- F32 dot (SCAFFOLD SIMD R1-2: the oracle gap the design doc names) --
    // No f32-dot C-vector existed; the prefill-attention dot swap needs a
    // generic-vs-arch dump pair for ggml_vec_dot_f32 at the pin. UPSTREAM
    // EXPORTS NO _generic SYMBOL for the f32 dot (unlike the quant
    // kernels): the generic scalar form is the #else branch of
    // ggml-cpu/vec.cpp:11 (accumulates into ggml_float = DOUBLE,
    // vec.cpp:127-133 at the pin) -- replicated verbatim below; the ARCH
    // arm is the pinned build's compiled ggml_vec_dot_f32 (the SIMD fold
    // the host build selected -- this GGML_NATIVE build picks the
    // AVX2+FMA 4x8-unroll fold of simd-mappings.h:608-640 on AVX2 hosts).
    // x/y ride one 1024-f32 buffer each (gen_activations determinism);
    // the k-ladder probes PREFIXES: 1 (scalar tail only), 100 (np=96 +
    // 4-element tail), 128 (head_dim class), 256 (block class), 1024
    // (STEP-multiple full buffer).
    {
        const int N_MAX = 1024;
        const int KS[] = {1, 100, 128, 256, 1024};
        const int NKS = (int)(sizeof(KS) / sizeof(KS[0]));
        static float x[1024], y[1024];
        gen_activations(x, N_MAX, 4242);
        gen_activations(y, N_MAX, 9797);
        write_file("f32dot_x.bin", x, sizeof(x));
        write_file("f32dot_y.bin", y, sizeof(y));

        float generic_out[5], arch_out[5];
        for (int i = 0; i < NKS; i++) {
            const int k = KS[i];
            // generic: upstream vec.cpp #else branch, verbatim (DOUBLE
            // accumulation of the f32 products, cast once at the end)
            double sumf = 0.0;
            for (int j = 0; j < k; j++) {
                sumf += (double)(x[j] * y[j]);
            }
            generic_out[i] = (float)sumf;
            // arch: the pinned build's own compiled kernel
            ggml_vec_dot_f32(k, &arch_out[i], sizeof(float), x, 0, y, 0, 1);
            printf("  f32dot k=%d generic=%.9g arch=%.9g\n", k, generic_out[i], arch_out[i]);
        }
        write_file("f32dot_ggml_generic.bin", generic_out, sizeof(generic_out));
        write_file("f32dot_ggml_arch.bin", arch_out, sizeof(arch_out));
        printf("  F32 dot generic-vs-arch pair written (x/y + %d k-ladder results)\n", NKS);

        // SCAFFOLD SIMD R1-② (2026-12-21c): the AVX-512 arm of the SAME
        // pair -- the pin's GGML_F32x16 arm transcribed verbatim
        // (f32_dot_avx512_transcription above), dumped ONLY on hosts with
        // avx512f (the laptop is AVX2-only; fishtank is Zen 5). The Rust
        // x16 translation is pinned BIT-EXACT against this file wherever
        // both the host and the vector exist.
        if (__builtin_cpu_supports("avx512f")) {
            float avx512_out[5];
            for (int i = 0; i < NKS; i++) {
                avx512_out[i] = f32_dot_avx512_transcription(KS[i], x, y);
                printf("  f32dot k=%d avx512=%.9g\n", KS[i], avx512_out[i]);
            }
            write_file("f32dot_ggml_avx512.bin", avx512_out, sizeof(avx512_out));
        } else {
            printf("  f32dot avx512 arm SKIPPED (host lacks avx512f)\n");
        }
    }

    printf("Done.\n");
    return 0;
}
