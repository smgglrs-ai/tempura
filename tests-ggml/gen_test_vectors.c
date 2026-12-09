// Generate test vectors by calling ggml's quantize/dequantize directly.
// Outputs binary files that Rust tests compare against.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

// ggml's CPU backend requires one-time init before its vec_dot kernels
// produce values (without it they silently return 0 — found 2026-12-09).
void ggml_cpu_init(void);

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

        write_file("iq4nl_src.bin", src, k * sizeof(float));
        write_file("iq4nl_quantized.bin", iq4nl_data, iq4nl_bytes);
        write_file("iq4nl_dequantized.bin", deq, k * sizeof(float));
        printf("  IQ4_NL written\n");

        free(iq4nl_data);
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

        write_file("iq4xs_src.bin", src, k * sizeof(float));
        write_file("iq4xs_quantized.bin", iq4xs_data, iq4xs_bytes);
        write_file("iq4xs_dequantized.bin", deq, k * sizeof(float));
        printf("  IQ4_XS written\n");

        free(iq4xs_data);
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

    printf("Done.\n");
    return 0;
}
