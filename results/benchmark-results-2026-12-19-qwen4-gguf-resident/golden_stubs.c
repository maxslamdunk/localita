#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "ggml.h"
void ggml_abort(const char *file, int line, const char *fmt, ...) { fprintf(stderr, "abort %s:%d\n", file, line); abort(); }
void ggml_bf16_to_fp32_row(const ggml_bf16_t *x, float *y, int64_t n) { for (int64_t i = 0; i < n; i++) { uint32_t u = (uint32_t)x[i].bits << 16; memcpy(&y[i], &u, 4); } }
size_t ggml_row_size(enum ggml_type t, int64_t ne) { abort(); }
const char *ggml_type_name(enum ggml_type t) { return "?"; }
size_t ggml_type_size(enum ggml_type t) { abort(); }
