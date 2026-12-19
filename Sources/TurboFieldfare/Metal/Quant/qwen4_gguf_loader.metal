#include <metal_stdlib>
using namespace metal;

// GGUF block decoders and a tile loader, shared by every kernel that reads
// GGUF-typed weights: the i-quant routed-expert prefill on the matrix units
// (qwen4_moe_iq_mpp.metal), and the resident projections of the ISTA
// migration (docs/QWEN4_ISTA_MIGRATION.md, Phase 4b). The only kernels here
// are `qwen4_gguf_dequant_rows_*`, one per type, for tests. The resident
// projections' GEMV and matrix-unit kernels are in qwen4_gguf_linear.metal.
//
// Compiled after qwen4_moe_iq.metal, whose codebooks (`qwen4_iq_grid_*`) and
// helpers (`qwen4_iq_u32`, `qwen4_iq_ksigns`) it reads; the order is
// `MetalContext.shaderModules`. Names start with `qwen4_gguf_` / `Qwen4GGUF`.
//
// The contract for a block type B (one struct per ggml type):
//
//   static constant constexpr uint kValues;  // values per block (256; GGUF Q8_0: 32)
//   static constant constexpr uint kBytes;   // bytes per block
//   // Values [16c, 16c + 16) of the block at `blk` as float, in out[0..3]
//   // (out[i] holds values 16c + 4i ... + 3); c < kValues / 16.
//   static void decode16(device const uint8_t* blk, uint c, thread float4 (&out)[4]);
//
// Each decode16 matches the CPU reference (`GGUFIQType.dequantize`, bit-exact
// with ggml) exactly in FP32: grid bytes, signs and FP16 scales are exact,
// and every product below is of two exactly representable factors whose
// result is exact in FP32. Callers that store half round once.
//
// Load widths (Metal/AGENTS.md): GGUF blocks are only 2-byte aligned inside a
// row (block sizes are even, rows start at even offsets), so every read is
// `uchar`, `ushort` or `half`; 4-byte values are two `ushort` loads.
//
// Extending (Phase 4b): a new type is one struct with decode16, plus its CPU
// reference matched against ggml golden blocks. Every GGUF type splits into
// 16-value chunks (K-quant sub-blocks are 16 or 32; IQ4_XS 32; Q8_0 is a
// 32-value block, two chunks; BF16 can be a pseudo-block with kValues = 16,
// kBytes = 32). qwen4_gguf_load_tile and the matmul kernels need no change.

// Four grid bytes as signed values: byte i negated where bit i of `bits` is set.
static inline float4 qwen4_gguf_signed4(uint g4, uint bits) {
    const uint m = ((bits * 0x00204081u) & 0x01010101u) * 0xFFu;
    return float4(as_type<char4>((g4 ^ m) + (m & 0x01010101u)));
}

struct Qwen4GGUFIQ2XXS {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 66;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint k = c >> 1, h = c & 1u;
        const float d = float(*(device const half*)b);
        const uint aux0 = qwen4_iq_u32(b + 2u + 8u * k);
        const uint aux1 = qwen4_iq_u32(b + 6u + 8u * k);
        const float scale = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        for (uint t = 0; t < 2u; ++t) {
            const uint l = 2u * h + t;
            const uint2 g = qwen4_iq_grid_iq2xxs[(aux0 >> (8u * l)) & 0xFFu];
            const uint s = qwen4_iq_ksigns((aux1 >> (7u * l)) & 127u);
            out[2u * t] = qwen4_gguf_signed4(g.x, s & 0xFu) * scale;
            out[2u * t + 1u] = qwen4_gguf_signed4(g.y, s >> 4) * scale;
        }
    }
};

struct Qwen4GGUFIQ2XS {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 74;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint k = c >> 1, h = c & 1u;
        const float d = float(*(device const half*)b);
        device const ushort* q = (device const ushort*)(b + 2u + 8u * k + 4u * h);
        const uint sc = (uint(b[66u + k]) >> (4u * h)) & 0xFu;
        const float scale = d * (0.5f + float(sc)) * 0.25f;
        for (uint t = 0; t < 2u; ++t) {
            const uint v = q[t];
            const uint2 g = qwen4_iq_grid_iq2xs[v & 511u];
            const uint s = qwen4_iq_ksigns(v >> 9);
            out[2u * t] = qwen4_gguf_signed4(g.x, s & 0xFu) * scale;
            out[2u * t + 1u] = qwen4_gguf_signed4(g.y, s >> 4) * scale;
        }
    }
};

struct Qwen4GGUFIQ2S {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 82;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint k = c >> 1, h = c & 1u;
        const float d = float(*(device const half*)b);
        const uint qh = b[66u + k];
        const uint sc = (uint(b[74u + k]) >> (4u * h)) & 0xFu;
        const float scale = d * (0.5f + float(sc)) * 0.25f;
        for (uint t = 0; t < 2u; ++t) {
            const uint l = 2u * h + t;
            const uint idx = uint(b[2u + 4u * k + l]) | ((qh << (8u - 2u * l)) & 0x300u);
            const uint2 g = qwen4_iq_grid_iq2s[idx];
            const uint s = b[34u + 4u * k + l];
            out[2u * t] = qwen4_gguf_signed4(g.x, s & 0xFu) * scale;
            out[2u * t + 1u] = qwen4_gguf_signed4(g.y, s >> 4) * scale;
        }
    }
};

struct Qwen4GGUFIQ3XXS {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 98;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint k = c >> 1, h = c & 1u;
        const float d = float(*(device const half*)b);
        const uint qw = qwen4_iq_u32(b + 2u + 8u * k + 4u * h);
        const uint aux = qwen4_iq_u32(b + 66u + 4u * k);
        const float scale = d * (0.5f + float(aux >> 28)) * 0.5f;
        for (uint t = 0; t < 2u; ++t) {
            const uint s = qwen4_iq_ksigns((aux >> (7u * (2u * h + t))) & 127u);
            const uint g1 = qwen4_iq_grid_iq3xxs[(qw >> (16u * t)) & 0xFFu];
            const uint g2 = qwen4_iq_grid_iq3xxs[(qw >> (16u * t + 8u)) & 0xFFu];
            out[2u * t] = qwen4_gguf_signed4(g1, s & 0xFu) * scale;
            out[2u * t + 1u] = qwen4_gguf_signed4(g2, s >> 4) * scale;
        }
    }
};

struct Qwen4GGUFIQ3S {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 110;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint k = c >> 1, h = c & 1u;
        const float d = float(*(device const half*)b);
        const uint qw = qwen4_iq_u32(b + 2u + 8u * k + 4u * h);
        const uint hb = (uint(b[66u + k]) >> (4u * h)) & 0xFu;
        const uint signs = *(device const ushort*)(b + 74u + 4u * k + 2u * h);
        const uint sc = (uint(b[106u + (k >> 1)]) >> (4u * (k & 1u))) & 0xFu;
        const float scale = d * float(1u + 2u * sc);
        for (uint m = 0; m < 4u; ++m) {
            const uint idx = ((qw >> (8u * m)) & 0xFFu) | (((hb >> m) & 1u) << 8);
            out[m] = qwen4_gguf_signed4(qwen4_iq_grid_iq3s[idx], (signs >> (4u * m)) & 0xFu) * scale;
        }
    }
};

struct Qwen4GGUFIQ1M {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 56;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint k = c >> 1, h = c & 1u;
        device const ushort* sc = (device const ushort*)(b + 48u);
        const uint s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
        const ushort dbits = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = float(as_type<half>(dbits));
        const uint s = sc[k >> 1];
        const float dl = d * float(2u * ((s >> (6u * (k & 1u) + 3u * h)) & 7u) + 1u);
        const uint qh = b[32u + 2u * k + h];
        for (uint t = 0; t < 2u; ++t) {
            const uint idx = uint(b[4u * k + 2u * h + t]) | ((qh << (8u - 4u * t)) & 0x700u);
            const uint2 g = qwen4_iq_grid_iq1s[idx];
            const float shift = (qh & (0x08u << (4u * t))) != 0u ? -0.125f : 0.125f;
            out[2u * t] = (float4(as_type<char4>(g.x)) + shift) * dl;
            out[2u * t + 1u] = (float4(as_type<char4>(g.y)) + shift) * dl;
        }
    }
};

// ---------------------------------------------------------------------------
// Resident types (Phase 4b): Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0 and BF16, matched
// to `GGUFResidentType.dequantizeBlock` (ggml's dequantize_row_*). Every
// product is exact in FP32 (an FP16 scale times integers of at most 13 bits
// in all), so a fused or unfused `d * q - m` rounds the same, once.

// 16 bytes at p (2-byte aligned) as four little-endian words, by ushort loads.
static inline void qwen4_gguf_words16(device const uint8_t* p, thread uint (&w)[4]) {
    device const ushort* u = (device const ushort*)p;
    for (uint i = 0; i < 4u; ++i) w[i] = uint(u[2u * i]) | (uint(u[2u * i + 1u]) << 16);
}

static inline float4 qwen4_gguf_bytes4(uint w) {
    return float4(float(w & 0xFFu), float((w >> 8) & 0xFFu), float((w >> 16) & 0xFFu), float(w >> 24));
}

// K-quants' get_scale_min_k4: 6-bit scale and min of sub-block j from the 12 bytes at q.
static inline float2 qwen4_gguf_scale_min_k4(device const uint8_t* q, uint j) {
    if (j < 4u) return float2(float(q[j] & 63u), float(q[j + 4u] & 63u));
    return float2(float((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4)),
                  float((q[j + 4u] >> 4) | ((q[j] >> 6) << 4)));
}

constant float qwen4_gguf_iq4nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f,
};

// d | dmin | scales[12] | qs[128]. Chunk c: 64-value group c / 4, low nibbles
// for (c / 2) even, high for odd, bytes 16 (c % 2) ... of the group's 32.
struct Qwen4GGUFQ4K {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 144;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint j = c >> 2, hi = (c >> 1) & 1u;
        const float2 sm = qwen4_gguf_scale_min_k4(b + 4u, 2u * j + hi);
        const float dl = float(*(device const half*)b) * sm.x;
        const float ml = float(*(device const half*)(b + 2u)) * sm.y;
        uint w[4];
        qwen4_gguf_words16(b + 16u + 32u * j + 16u * (c & 1u), w);
        for (uint i = 0; i < 4u; ++i) {
            out[i] = dl * qwen4_gguf_bytes4((w[i] >> (4u * hi)) & 0x0F0F0F0Fu) - ml;
        }
    }
    // sum of the 16 weights times x (xsum = sum of x), for GEMVs: the scale
    // and min are applied once per chunk.
    static float dot16(device const uint8_t* b, uint c, thread const float4 (&x)[4], float xsum) {
        const uint j = c >> 2, hi = (c >> 1) & 1u;
        const float2 sm = qwen4_gguf_scale_min_k4(b + 4u, 2u * j + hi);
        uint w[4];
        qwen4_gguf_words16(b + 16u + 32u * j + 16u * (c & 1u), w);
        float q = 0.0f;
        for (uint i = 0; i < 4u; ++i) q += dot(qwen4_gguf_bytes4((w[i] >> (4u * hi)) & 0x0F0F0F0Fu), x[i]);
        return float(*(device const half*)b) * sm.x * q - float(*(device const half*)(b + 2u)) * sm.y * xsum;
    }
};

// d | dmin | scales[12] | qh[32] | qs[128]: Q4_K's layout plus a fifth bit,
// bit 2j (low nibbles) or 2j + 1 (high) of qh[l] for value l of group j.
struct Qwen4GGUFQ5K {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 176;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint j = c >> 2, hi = (c >> 1) & 1u, l0 = 16u * (c & 1u);
        const float2 sm = qwen4_gguf_scale_min_k4(b + 4u, 2u * j + hi);
        const float dl = float(*(device const half*)b) * sm.x;
        const float ml = float(*(device const half*)(b + 2u)) * sm.y;
        uint w[4], h[4];
        qwen4_gguf_words16(b + 48u + 32u * j + l0, w);
        qwen4_gguf_words16(b + 16u + l0, h);
        const uint bit = 2u * j + hi;
        for (uint i = 0; i < 4u; ++i) {
            const uint q = ((w[i] >> (4u * hi)) & 0x0F0F0F0Fu) | (((h[i] >> bit) & 0x01010101u) << 4);
            out[i] = dl * qwen4_gguf_bytes4(q) - ml;
        }
    }
    static float dot16(device const uint8_t* b, uint c, thread const float4 (&x)[4], float xsum) {
        const uint j = c >> 2, hi = (c >> 1) & 1u, l0 = 16u * (c & 1u);
        const float2 sm = qwen4_gguf_scale_min_k4(b + 4u, 2u * j + hi);
        uint w[4], h[4];
        qwen4_gguf_words16(b + 48u + 32u * j + l0, w);
        qwen4_gguf_words16(b + 16u + l0, h);
        const uint bit = 2u * j + hi;
        float q = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            q += dot(qwen4_gguf_bytes4(((w[i] >> (4u * hi)) & 0x0F0F0F0Fu) | (((h[i] >> bit) & 0x01010101u) << 4)), x[i]);
        }
        return float(*(device const half*)b) * sm.x * q - float(*(device const half*)(b + 2u)) * sm.y * xsum;
    }
};

// ql[128] | qh[64] | scales[16] (int8) | d. Chunk c: 128-value half n = c / 8,
// quarter k = (c / 2) % 4, values l0 = 16 (c % 2) ... of 32; one scale each.
struct Qwen4GGUFQ6K {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 210;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint n = c >> 3, k = (c >> 1) & 3u, l0 = 16u * (c & 1u);
        const float d = float(*(device const half*)(b + 208u));
        const float dl = d * float(as_type<char>(b[192u + 8u * n + (c & 1u) + 2u * k]));
        uint w[4], h[4];
        qwen4_gguf_words16(b + 64u * n + 32u * (k & 1u) + l0, w);
        qwen4_gguf_words16(b + 128u + 32u * n + l0, h);
        for (uint i = 0; i < 4u; ++i) {
            const uint q = ((w[i] >> (4u * (k >> 1))) & 0x0F0F0F0Fu) | (((h[i] >> (2u * k)) & 0x03030303u) << 4);
            out[i] = dl * (qwen4_gguf_bytes4(q) - 32.0f);
        }
    }
    static float dot16(device const uint8_t* b, uint c, thread const float4 (&x)[4], float xsum) {
        const uint n = c >> 3, k = (c >> 1) & 3u, l0 = 16u * (c & 1u);
        const float dl = float(*(device const half*)(b + 208u)) * float(as_type<char>(b[192u + 8u * n + (c & 1u) + 2u * k]));
        uint w[4], h[4];
        qwen4_gguf_words16(b + 64u * n + 32u * (k & 1u) + l0, w);
        qwen4_gguf_words16(b + 128u + 32u * n + l0, h);
        float q = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            q += dot(qwen4_gguf_bytes4(((w[i] >> (4u * (k >> 1))) & 0x0F0F0F0Fu) | (((h[i] >> (2u * k)) & 0x03030303u) << 4)), x[i]);
        }
        return dl * (q - 32.0f * xsum);
    }
};

// d | scales_h (uint16) | scales_l[4] | qs[128]. Chunk c: 32-value sub-block
// c / 2, low nibbles for even c, high for odd, through kvalues_iq4nl.
struct Qwen4GGUFIQ4XS {
    static constant constexpr uint kValues = 256;
    static constant constexpr uint kBytes = 136;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const uint ib = c >> 1, hi = c & 1u;
        const uint sh = uint(*(device const ushort*)(b + 2u));
        const int ls = int(((uint(b[4u + ib / 2u]) >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4));
        const float dl = float(*(device const half*)b) * float(ls - 32);
        uint w[4];
        qwen4_gguf_words16(b + 8u + 16u * ib, w);
        for (uint i = 0; i < 4u; ++i) {
            const uint q = (w[i] >> (4u * hi)) & 0x0F0F0F0Fu;
            out[i] = dl * float4(qwen4_gguf_iq4nl[q & 0xFu], qwen4_gguf_iq4nl[(q >> 8) & 0xFu],
                                 qwen4_gguf_iq4nl[(q >> 16) & 0xFu], qwen4_gguf_iq4nl[q >> 24]);
        }
    }
    static float dot16(device const uint8_t* b, uint c, thread const float4 (&x)[4], float) {
        float4 v[4];
        decode16(b, c, v);
        return dot(v[0], x[0]) + dot(v[1], x[1]) + dot(v[2], x[2]) + dot(v[3], x[3]);
    }
};

// GGUF Q8_0: d | qs[32] (int8), a 32-value block, two chunks.
struct Qwen4GGUFQ8_0 {
    static constant constexpr uint kValues = 32;
    static constant constexpr uint kBytes = 34;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        const float d = float(*(device const half*)b);
        uint w[4];
        qwen4_gguf_words16(b + 2u + 16u * c, w);
        for (uint i = 0; i < 4u; ++i) out[i] = float4(as_type<char4>(w[i])) * d;
    }
    static float dot16(device const uint8_t* b, uint c, thread const float4 (&x)[4], float) {
        uint w[4];
        qwen4_gguf_words16(b + 2u + 16u * c, w);
        float q = 0.0f;
        for (uint i = 0; i < 4u; ++i) q += dot(float4(as_type<char4>(w[i])), x[i]);
        return float(*(device const half*)b) * q;
    }
};

// BF16 as a 16-value pseudo-block of 32 bytes.
struct Qwen4GGUFBF16 {
    static constant constexpr uint kValues = 16;
    static constant constexpr uint kBytes = 32;
    static void decode16(device const uint8_t* b, uint c, thread float4 (&out)[4]) {
        device const ushort* u = (device const ushort*)b;
        for (uint i = 0; i < 4u; ++i) {
            out[i] = float4(as_type<float>(uint(u[4u * i]) << 16), as_type<float>(uint(u[4u * i + 1u]) << 16),
                            as_type<float>(uint(u[4u * i + 2u]) << 16), as_type<float>(uint(u[4u * i + 3u]) << 16));
        }
    }
    static float dot16(device const uint8_t* b, uint c, thread const float4 (&x)[4], float) {
        float4 v[4];
        decode16(b, c, v);
        return dot(v[0], x[0]) + dot(v[1], x[1]) + dot(v[2], x[2]) + dot(v[3], x[3]);
    }
};

// Rows [row0, row0 + ROWS) of a row-major matrix of B blocks (`row_bytes`
// per row), columns [k0, k0 + KS), into dst[ROWS][KS] as half. Rows at or
// past `row_end` are written as zeros. Every thread of the threadgroup calls
// it; thread `tid` of `nthreads` takes 16-value chunks tid, tid + nthreads,
// ..., so adjacent threads read adjacent chunks of one row. `k0` and KS are
// multiples of 16; a chunk never straddles blocks. No barrier inside.
template <typename B, uint ROWS, uint KS>
static inline void qwen4_gguf_load_tile(device const uint8_t* m, uint row_bytes, uint row0, uint row_end,
                                        uint k0, threadgroup half* dst, uint tid, uint nthreads) {
    static_assert(KS % 16 == 0, "KS must be a multiple of 16");
    constexpr uint kChunks = KS / 16;
    for (uint i = tid; i < ROWS * kChunks; i += nthreads) {
        const uint r = i / kChunks, cc = i % kChunks;
        threadgroup half4* o = (threadgroup half4*)(dst + r * KS + cc * 16u);
        const uint row = row0 + r;
        if (row < row_end) {
            const uint col = k0 + cc * 16u;
            float4 v[4];
            B::decode16(m + row * row_bytes + (col / B::kValues) * B::kBytes, (col % B::kValues) / 16u, v);
            for (uint j = 0; j < 4u; ++j) o[j] = half4(v[j]);
        } else {
            for (uint j = 0; j < 4u; ++j) o[j] = half4(0.0h);
        }
    }
}

// Test kernel, one per type: rows x cols values of a row-major matrix of B
// blocks into float, one thread per 16-value chunk. The device kernel suites
// use it to hold each decode16 to the CPU reference exactly.
struct Qwen4GGUFDequantParams {
    uint rows;
    uint cols;
    uint row_bytes;
};

template <typename B>
static inline void qwen4_gguf_dequant_rows(device const uint8_t* m, device float* out,
                                           constant Qwen4GGUFDequantParams& p, uint gid) {
    const uint chunks = p.cols / 16u;
    if (gid >= p.rows * chunks) return;
    const uint row = gid / chunks, col = (gid % chunks) * 16u;
    float4 v[4];
    B::decode16(m + row * p.row_bytes + (col / B::kValues) * B::kBytes, (col % B::kValues) / 16u, v);
    device float4* o = (device float4*)(out + row * p.cols + col);
    for (uint j = 0; j < 4u; ++j) o[j] = v[j];
}

#define QWEN4_GGUF_DEQUANT_KERNEL(B, S)                                                   \
kernel void qwen4_gguf_dequant_rows_##S(device const uint8_t* m [[buffer(0)]],            \
                                        device float* out [[buffer(1)]],                  \
                                        constant Qwen4GGUFDequantParams& p [[buffer(2)]], \
                                        uint gid [[thread_position_in_grid]]) {           \
    qwen4_gguf_dequant_rows<B>(m, out, p, gid);                                           \
}

QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFIQ2XXS, iq2xxs)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFIQ2XS, iq2xs)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFIQ2S, iq2s)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFIQ3XXS, iq3xxs)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFIQ3S, iq3s)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFIQ1M, iq1m)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFQ4K, q4k)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFQ5K, q5k)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFQ6K, q6k)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFIQ4XS, iq4xs)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFQ8_0, q8_0)
QWEN4_GGUF_DEQUANT_KERNEL(Qwen4GGUFBF16, bf16)
