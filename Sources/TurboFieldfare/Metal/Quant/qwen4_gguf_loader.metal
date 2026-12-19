#include <metal_stdlib>
using namespace metal;

// GGUF block decoders and a tile loader, shared by every kernel that reads
// GGUF-typed weights: the i-quant routed-expert prefill on the matrix units
// (qwen4_moe_iq_mpp.metal), and the resident projections of the ISTA
// migration (docs/QWEN4_ISTA_MIGRATION.md, Phase 4b). The only kernels here
// are `qwen4_gguf_dequant_rows_*`, one per type, for tests.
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
