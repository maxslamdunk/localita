// Dequantize raw GGUF blocks with ggml's own reference routines (ggml-quants.c).
//   golden4b TYPE_ID in.bin out.bin
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "ggml.h"
#include "ggml-quants.h"
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int t = atoi(argv[1]);
    FILE *f = fopen(argv[2], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *in = malloc(n); fread(in, 1, n, f); fclose(f);
    long bs, bk;
    switch (t) {
        case GGML_TYPE_Q4_K: bs = sizeof(block_q4_K); bk = QK_K; break;
        case GGML_TYPE_Q5_K: bs = sizeof(block_q5_K); bk = QK_K; break;
        case GGML_TYPE_Q6_K: bs = sizeof(block_q6_K); bk = QK_K; break;
        case GGML_TYPE_IQ4_XS: bs = sizeof(block_iq4_xs); bk = QK_K; break;
        case GGML_TYPE_Q8_0: bs = sizeof(block_q8_0); bk = QK8_0; break;
        case GGML_TYPE_BF16: bs = 2; bk = 1; break;
        default: return 3;
    }
    long k = n / bs * bk;
    float *out = malloc(k * 4);
    switch (t) {
        case GGML_TYPE_Q4_K: dequantize_row_q4_K(in, out, k); break;
        case GGML_TYPE_Q5_K: dequantize_row_q5_K(in, out, k); break;
        case GGML_TYPE_Q6_K: dequantize_row_q6_K(in, out, k); break;
        case GGML_TYPE_IQ4_XS: dequantize_row_iq4_xs(in, out, k); break;
        case GGML_TYPE_Q8_0: dequantize_row_q8_0(in, out, k); break;
        case GGML_TYPE_BF16: ggml_bf16_to_fp32_row(in, out, k); break;
    }
    f = fopen(argv[3], "wb"); fwrite(out, 4, k, f); fclose(f);
    printf("type %d: %ld blocks of %ld B -> %ld floats\n", t, n / bs, bs, k);
    return 0;
}
