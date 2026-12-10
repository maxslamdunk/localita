// Dequantize raw GGUF blocks with ggml's own CPU routine (type traits' to_float).
// The Swift CPU reference (GGUFIQReference) is checked against this output.
//   golden_dequant TYPE_ID in.bin out.bin   (in: whole blocks; out: float32, 256 per block)
#include <stdio.h>
#include <stdlib.h>
#include "ggml.h"

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s TYPE_ID in.bin out.bin\n", argv[0]); return 2; }
    enum ggml_type t = (enum ggml_type) atoi(argv[1]);
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *in = malloc(n);
    if (fread(in, 1, n, f) != (size_t) n) { perror("read"); return 1; }
    fclose(f);
    size_t bs = ggml_type_size(t), bk = ggml_blck_size(t);
    if (n % bs) { fprintf(stderr, "%ld bytes is not whole %zu-byte blocks\n", n, bs); return 1; }
    int64_t k = (int64_t) (n / bs) * bk;
    float *out = malloc(k * sizeof(float));
    const struct ggml_type_traits *tr = ggml_get_type_traits(t);
    if (!tr->to_float) { fprintf(stderr, "no to_float for type %d\n", t); return 1; }
    tr->to_float(in, out, k);
    f = fopen(argv[3], "wb");
    fwrite(out, sizeof(float), k, f);
    fclose(f);
    printf("%s: %ld blocks -> %lld floats\n", ggml_type_name(t), n / (long) bs, (long long) k);
    return 0;
}
