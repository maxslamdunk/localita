#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4_gguf_linear — Qwen4's resident projections in their GGUF types
// (ISTA migration Phase 4b, results/benchmark-results-2026-12-19-qwen4-gguf-resident/):
// Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0 and BF16, through the block decoders of
// qwen4_gguf_loader.metal (compiled before this file).
//
//   qwen4_gguf_gemv_<s>       y[r] = sum_k W[r, k] x[k], one token (decode).
//   qwen4_gguf_gemv16_<s>     the same with 16 lanes per row, for K < 512.
//   qwen4_gguf_mpp_<s>        y[t, r] over a prefill chunk, on the matrix units.
//
// W is `m` rows of `row_bytes` (n / kValues blocks each); x and y are FP16,
// as in qwen4_linear.metal. Weight reads are `ushort` or narrower: GGUF blocks
// are 2-byte aligned (Metal/AGENTS.md). x is read as `half4`: the wrapper
// requires an 8-byte aligned x offset.
// ============================================================================

struct Qwen4GGUFLinearParams {
    uint m;          // rows of W
    uint n;          // columns of W, a multiple of the block's values (MPP: of 64)
    uint t;          // tokens
    uint xStride;    // elements between tokens in x
    uint yStride;    // elements between tokens in y
    uint rowBytes;   // bytes per row of W
};

constant constexpr uint kQwen4GGUFGemvRowsPerSG = 4;
constant constexpr uint kQwen4GGUFGemvSGs = 2;

// LPR lanes per row: lane `lane % LPR` of row group `lane / LPR` takes 16-value
// chunks c, c + LPR, ...; each simdgroup does 32 / LPR row groups of 4 rows.
// Grid: ceil(m / (2 * 4 * 32 / LPR)) threadgroups of 64 threads.
template <typename B, uint LPR>
static inline void qwen4_gguf_gemv(device const uint8_t* W, device const half* x, device half* y,
                                   constant Qwen4GGUFLinearParams& p, uint tg, uint sg, uint lane) {
    constexpr uint kGroups = 32u / LPR;
    const uint sub = lane % LPR, grp = lane / LPR;
    const uint row0 = ((tg * kQwen4GGUFGemvSGs + sg) * kGroups + grp) * kQwen4GGUFGemvRowsPerSG;
    const uint chunks = p.n / 16u;
    float acc[kQwen4GGUFGemvRowsPerSG] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row0 < p.m) {
        const uint rows = min(kQwen4GGUFGemvRowsPerSG, p.m - row0);
        for (uint c = sub; c < chunks; c += LPR) {
            device const half4* xp = (device const half4*)(x + 16u * c);
            const float4 xv[4] = {float4(xp[0]), float4(xp[1]), float4(xp[2]), float4(xp[3])};
            const float xsum = dot(xv[0] + xv[1] + xv[2] + xv[3], float4(1.0f));
            const uint col = 16u * c;
            const ulong blockOff = ulong(col / B::kValues) * B::kBytes;
            const uint cc = (col % B::kValues) / 16u;
            for (uint r = 0; r < kQwen4GGUFGemvRowsPerSG; ++r) {
                if (r < rows) {
                    acc[r] += B::dot16(W + ulong(row0 + r) * ulong(p.rowBytes) + blockOff, cc, xv, xsum);
                }
            }
        }
    }
    for (uint r = 0; r < kQwen4GGUFGemvRowsPerSG; ++r) {
        float v = acc[r];
        for (uint o = LPR / 2u; o > 0u; o >>= 1) v += simd_shuffle_xor(v, ushort(o));
        if (sub == 0u && row0 + r < p.m) y[row0 + r] = half(v);
    }
}

#define QWEN4_GGUF_GEMV_KERNELS(B, S)                                                        \
kernel void qwen4_gguf_gemv_##S(device const uint8_t* W [[buffer(0)]],                       \
                                device const half* x [[buffer(1)]],                          \
                                device half* y [[buffer(2)]],                                \
                                constant Qwen4GGUFLinearParams& p [[buffer(3)]],             \
                                uint tg [[threadgroup_position_in_grid]],                    \
                                uint sg [[simdgroup_index_in_threadgroup]],                  \
                                uint lane [[thread_index_in_simdgroup]]) {                   \
    qwen4_gguf_gemv<B, 32>(W, x, y, p, tg, sg, lane);                                        \
}                                                                                            \
kernel void qwen4_gguf_gemv16_##S(device const uint8_t* W [[buffer(0)]],                     \
                                  device const half* x [[buffer(1)]],                        \
                                  device half* y [[buffer(2)]],                              \
                                  constant Qwen4GGUFLinearParams& p [[buffer(3)]],           \
                                  uint tg [[threadgroup_position_in_grid]],                  \
                                  uint sg [[simdgroup_index_in_threadgroup]],                \
                                  uint lane [[thread_index_in_simdgroup]]) {                 \
    qwen4_gguf_gemv<B, 16>(W, x, y, p, tg, sg, lane);                                        \
}

QWEN4_GGUF_GEMV_KERNELS(Qwen4GGUFQ4K, q4k)
QWEN4_GGUF_GEMV_KERNELS(Qwen4GGUFQ5K, q5k)
QWEN4_GGUF_GEMV_KERNELS(Qwen4GGUFQ6K, q6k)
QWEN4_GGUF_GEMV_KERNELS(Qwen4GGUFIQ4XS, iq4xs)
QWEN4_GGUF_GEMV_KERNELS(Qwen4GGUFQ8_0, q8_0)
QWEN4_GGUF_GEMV_KERNELS(Qwen4GGUFBF16, bf16)

#if defined(__HAVE_TENSOR__)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// The prefill matmul: 64 tokens x 64 rows per threadgroup, 4 simdgroups
// (the tiling of format 1.x's retired 8-bit matmul), with the weight tile
// decoded by qwen4_gguf_load_tile. n must be a multiple of QWEN4_GGUF_MPP_KS.
#ifndef QWEN4_GGUF_MPP_KS
#define QWEN4_GGUF_MPP_KS 64
#endif
constant constexpr int kQwen4GGUFMppTokens = 64;
constant constexpr int kQwen4GGUFMppRows = 64;
constant constexpr int kQwen4GGUFMppKS = QWEN4_GGUF_MPP_KS;

template <typename B>
static inline void qwen4_gguf_mpp(device const uint8_t* W, device half* x, device half* y,
                                  constant Qwen4GGUFLinearParams& p, threadgroup half* wtile,
                                  uint2 tgid, uint lid, uint nthreads) {
    constexpr auto descriptor = matmul2d_descriptor(
        kQwen4GGUFMppTokens, kQwen4GGUFMppRows, kQwen4GGUFMppKS, false, true, false);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    using device_half_tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    threadgroup_half_tensor tileB(wtile, dextents<int32_t, 2>(kQwen4GGUFMppKS, kQwen4GGUFMppRows),
                                  array<int32_t, 2>({1, kQwen4GGUFMppKS}));
    device_half_tensor firstA(x, dextents<int32_t, 2>(kQwen4GGUFMppKS, int32_t(p.t)),
                              array<int32_t, 2>({1, int32_t(p.xStride)}));
    auto firstTileA = firstA.slice(0, int32_t(tgid.y) * kQwen4GGUFMppTokens);
    auto acc = op.get_destination_cooperative_tensor<decltype(firstTileA), decltype(tileB), float>();
    auto part = op.get_destination_cooperative_tensor<decltype(firstTileA), decltype(tileB), float>();
    for (int e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

    const uint row0 = tgid.x * uint(kQwen4GGUFMppRows);
    for (uint k0 = 0; k0 < p.n; k0 += uint(kQwen4GGUFMppKS)) {
        qwen4_gguf_load_tile<B, uint(kQwen4GGUFMppRows), uint(kQwen4GGUFMppKS)>(
            W, p.rowBytes, row0, p.m, k0, wtile, lid, nthreads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = 0; e < part.get_capacity(); ++e) part[e] = 0.0f;
        device_half_tensor tA(x + k0, dextents<int32_t, 2>(kQwen4GGUFMppKS, int32_t(p.t)),
                              array<int32_t, 2>({1, int32_t(p.xStride)}));
        auto tileA = tA.slice(0, int32_t(tgid.y) * kQwen4GGUFMppTokens);
        op.run(tileA, tileB, part);
        for (int e = 0; e < acc.get_capacity(); ++e) acc[e] += part[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto pos = acc.get_multidimensional_index(e);
        const uint r = row0 + uint(pos[0]);
        const uint t = tgid.y * uint(kQwen4GGUFMppTokens) + uint(pos[1]);
        if (t < p.t && r < p.m) y[t * p.yStride + r] = half(acc[e]);
    }
}

// Grid: (ceil(m / 64), ceil(t / 64)) threadgroups of 128 threads.
#define QWEN4_GGUF_MPP_KERNEL(B, S)                                                            \
kernel void qwen4_gguf_mpp_##S(device const uint8_t* W [[buffer(0)]],                          \
                               device half* x [[buffer(1)]],                                   \
                               device half* y [[buffer(2)]],                                   \
                               constant Qwen4GGUFLinearParams& p [[buffer(3)]],                \
                               uint3 tgid [[threadgroup_position_in_grid]],                    \
                               uint3 lid [[thread_position_in_threadgroup]],                   \
                               uint3 nthreads [[threads_per_threadgroup]]) {                   \
    threadgroup half wtile[kQwen4GGUFMppRows * kQwen4GGUFMppKS];                               \
    qwen4_gguf_mpp<B>(W, x, y, p, wtile, tgid.xy, lid.x, nthreads.x);                          \
}

QWEN4_GGUF_MPP_KERNEL(Qwen4GGUFQ4K, q4k)
QWEN4_GGUF_MPP_KERNEL(Qwen4GGUFQ5K, q5k)
QWEN4_GGUF_MPP_KERNEL(Qwen4GGUFQ6K, q6k)
QWEN4_GGUF_MPP_KERNEL(Qwen4GGUFIQ4XS, iq4xs)
QWEN4_GGUF_MPP_KERNEL(Qwen4GGUFQ8_0, q8_0)
QWEN4_GGUF_MPP_KERNEL(Qwen4GGUFBF16, bf16)

#endif // __HAVE_TENSOR__
