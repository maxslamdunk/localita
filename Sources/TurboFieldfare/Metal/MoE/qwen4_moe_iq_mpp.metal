#include <metal_stdlib>
using namespace metal;

// Qwen4's routed-expert prefill for GGUF i-quant experts on the matrix units
// (MPP matmul2d). Replaces the simple qwen4_moe_iq_prefill_* kernels, which
// decoded every weight row once per token on the shader cores.
// results/benchmark-results-2026-12-18-ios-qwen4-iq-prefill-mpp/targets.md has
// the arithmetic and the targets.
//
// One tile is up to 8 experts (slots), as Qwen4ForwardRunner cuts a chunk.
// The host lists the tile's (token, weight) pairs slot-major, and cuts each
// slot's pairs into pair-tiles of at most 32 (`Qwen4IQMppTile`), in slot
// order. Two kernels per type, one dispatch each:
//
//   gate_up: grid (F / 64, pair-tiles). For each step of KS inputs, stage the
//     pairs' FP16 inputs and 64 gate and 64 up rows decoded to FP16 by the
//     GGUF loader (qwen4_gguf_loader.metal), then one 32x64xKS matmul2d per
//     projection, FP32 accumulation. silu(g) * u goes out as FP16 with a
//     power-of-two scale per pair and 64-row block (as Gemma's
//     prefill_routed_gate_up_tensorops), so values past FP16's range keep
//     FP16's relative precision.
//   down: grid D / DR. Each threadgroup owns DR output rows of every token and
//     walks the tile's pair-tiles in order: 32 x DR x F matmul, then
//     y[token] += w * sum. One threadgroup owns each output element, so the
//     adds need no atomics and happen in slot order, as the old kernel's did:
//     the result is deterministic.
//
// Needs MSL 4 tensor ops (__HAVE_TENSOR__). Without them these kernels do not
// exist, and Qwen4RoutedExpertsIQ refuses to prefill (no fallback).
// Compiled after qwen4_moe_iq.metal (Qwen4MoEIQRoutedBlobs, Qwen4MoEIQOffsets,
// qwen4_iq_silu) and qwen4_gguf_loader.metal.

// Pairs per pair-tile and a pair-tile's index entry; mirrored in
// Qwen4RoutedExpertsIQ.swift (`Qwen4IQPrefillLists`).
constant constexpr uint kQwen4IQMppPairs = 32;
struct Qwen4IQMppTile {
    uint slot;
    uint start;    // first assignment row
    uint count;    // pairs, 1...32
    uint reserved;
};

struct Qwen4IQMppParams {
    uint D;
    uint F;
    uint tile_count;
    uint reserved;
};

#if defined(__HAVE_TENSOR__)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Tile shape. KS / DOWN_KS are the steps along the reduction of gate/up and
// down (32 or 64: each must divide the 64-row activation scale block); DR the
// output rows per down threadgroup. Qwen4IQPrefillVariantBench compiles other
// values through these macros. The defaults won the M1 sweep (bench-m1-*.txt
// beside targets.md). QWEN4_IQ_MPP_DOWN_ROWS is mirrored in
// Qwen4RoutedExpertsIQ.prefillDownRows.
#ifndef QWEN4_IQ_MPP_KS
#define QWEN4_IQ_MPP_KS 32
#endif
#ifndef QWEN4_IQ_MPP_DOWN_KS
#define QWEN4_IQ_MPP_DOWN_KS 32
#endif
#ifndef QWEN4_IQ_MPP_DOWN_ROWS
#define QWEN4_IQ_MPP_DOWN_ROWS 64
#endif
constant constexpr int kQwen4IQMppRows = 64;          // gate/up rows a threadgroup, = scale block
constant constexpr int kQwen4IQMppStep = QWEN4_IQ_MPP_KS;
constant constexpr int kQwen4IQMppDownStep = QWEN4_IQ_MPP_DOWN_KS;
constant constexpr int kQwen4IQMppDownRows = QWEN4_IQ_MPP_DOWN_ROWS;
constant constexpr uint kQwen4IQMppMaxBlocks = 16;    // F up to 1024
static_assert(64 % QWEN4_IQ_MPP_KS == 0 && 64 % QWEN4_IQ_MPP_DOWN_KS == 0,
              "KS must divide the 64-row scale block");

using qwen4_iq_tg_half_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

template <typename B>
static inline void qwen4_iq_mpp_gate_up(
    device const Qwen4MoEIQRoutedBlobs& routed,
    constant Qwen4MoEIQOffsets& offs,
    device const half* x,
    device half* acts,
    device float* scales,
    constant Qwen4IQMppTile* tiles,
    device const uint* assign_token,
    constant Qwen4IQMppParams& p,
    uint2 tg, uint tid,
    threadgroup half* xs,      // [P][KS]
    threadgroup half* wbuf,    // [2][R][KS] half, then [P][R] float
    threadgroup uint* tokens   // [P]
) {
    constexpr int P = int(kQwen4IQMppPairs), R = kQwen4IQMppRows, KS = kQwen4IQMppStep;
    constexpr auto desc = matmul2d_descriptor(
        P, R, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const Qwen4IQMppTile tile = tiles[tg.y];
    const uint row0 = tg.x * uint(R);
    if (tid < uint(P)) tokens[tid] = tid < tile.count ? assign_token[tile.start + tid] : 0u;
    device const uint8_t* expert = routed.blob[tile.slot];
    device const uint8_t* G = expert + offs.gate_off;
    device const uint8_t* U = expert + offs.up_off;
    const uint row_bytes = (p.D / B::kValues) * B::kBytes;
    threadgroup half* wg = wbuf;
    threadgroup half* wu = wbuf + R * KS;

    qwen4_iq_tg_half_tensor x_t(xs, dextents<int32_t, 2>(KS, P), array<int32_t, 2>({1, KS}));
    qwen4_iq_tg_half_tensor g_t(wg, dextents<int32_t, 2>(KS, R), array<int32_t, 2>({1, KS}));
    qwen4_iq_tg_half_tensor u_t(wu, dextents<int32_t, 2>(KS, R), array<int32_t, 2>({1, KS}));
    auto cg = op.get_destination_cooperative_tensor<decltype(x_t), decltype(g_t), float>();
    auto cu = op.get_destination_cooperative_tensor<decltype(x_t), decltype(u_t), float>();
    for (int e = 0; e < cg.get_capacity(); ++e) { cg[e] = 0.0f; cu[e] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Staging: four threads a pair, KS / 4 inputs each.
    constexpr uint kPerThread4 = uint(KS) / 16u;   // half4s per thread
    const uint stage_pair = tid / 4u;
    const uint stage_k = (tid % 4u) * (uint(KS) / 4u);
    threadgroup half4* x_dst = (threadgroup half4*)(xs + stage_pair * uint(KS) + stage_k);
    const bool stage_live = stage_pair < tile.count;
    device const half* x_row = x + tokens[stage_pair] * p.D + stage_k;
    for (uint c = 0; c < p.D / uint(KS); ++c) {
        if (stage_live) {
            device const half4* src = (device const half4*)(x_row + c * uint(KS));
            for (uint i = 0; i < kPerThread4; ++i) x_dst[i] = src[i];
        } else {
            for (uint i = 0; i < kPerThread4; ++i) x_dst[i] = half4(0.0h);
        }
        qwen4_gguf_load_tile<B, uint(R), uint(KS)>(G, row_bytes, row0, p.F, c * uint(KS), wg, tid, 128u);
        qwen4_gguf_load_tile<B, uint(R), uint(KS)>(U, row_bytes, row0, p.F, c * uint(KS), wu, tid, 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(x_t, g_t, cg);
        op.run(x_t, u_t, cu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The two accumulators share one layout: each activation forms in registers.
    threadgroup float* space = (threadgroup float*)wbuf;
    for (int e = 0; e < cg.get_capacity(); ++e) {
        if (!cg.is_valid_element(e)) continue;
        const auto pos = cg.get_multidimensional_index(e);
        space[uint(pos[1]) * uint(R) + uint(pos[0])] = qwen4_iq_silu(cg[e]) * cu[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Four adjacent lanes a pair, sixteen rows each.
    const uint pr = tid / 4u;
    const uint r0 = (tid % 4u) * 16u;
    float peak = 0.0f;
    for (uint i = 0; i < 16u; ++i) peak = max(peak, abs(space[pr * uint(R) + r0 + i]));
    peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
    peak = max(peak, simd_shuffle_xor(peak, ushort(2)));
    int exponent = 0;
    frexp(peak, exponent);   // peak < 2^exponent
    const float to_half = ldexp(1.0f, 14 - exponent);
    if (pr < tile.count) {
        const uint row = tile.start + pr;
        device half4* dst = (device half4*)(acts + row * p.F + row0 + r0);
        for (uint i = 0; i < 4u; ++i) {
            const uint o = pr * uint(R) + r0 + 4u * i;
            dst[i] = half4(float4(space[o], space[o + 1u], space[o + 2u], space[o + 3u]) * to_half);
        }
        if (tid % 4u == 0u) scales[row * (p.F / uint(R)) + tg.x] = ldexp(1.0f, exponent - 14);
    }
}

template <typename B>
static inline void qwen4_iq_mpp_down(
    device const Qwen4MoEIQRoutedBlobs& routed,
    constant Qwen4MoEIQOffsets& offs,
    device const half* acts,
    device const float* scales,
    constant Qwen4IQMppTile* tiles,
    device const uint* assign_token,
    device const float* assign_weight,
    device float* y,
    constant Qwen4IQMppParams& p,
    uint tg, uint tid,
    threadgroup half* xs,          // [P][DOWN_KS]
    threadgroup half* wd,          // [DR][DOWN_KS]
    threadgroup float* relative,   // [P][F / 64]
    threadgroup float* pair_scale, // [P]: largest block scale x routing weight
    threadgroup uint* dest         // [P]
) {
    constexpr int P = int(kQwen4IQMppPairs), DR = kQwen4IQMppDownRows, KS = kQwen4IQMppDownStep;
    constexpr auto desc = matmul2d_descriptor(
        P, DR, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const uint row0 = tg * uint(DR);
    const uint blocks = p.F / uint(kQwen4IQMppRows);
    const uint row_bytes = (p.F / B::kValues) * B::kBytes;
    qwen4_iq_tg_half_tensor a_t(xs, dextents<int32_t, 2>(KS, P), array<int32_t, 2>({1, KS}));
    qwen4_iq_tg_half_tensor w_t(wd, dextents<int32_t, 2>(KS, DR), array<int32_t, 2>({1, KS}));
    constexpr uint kPerThread4 = uint(KS) / 16u;
    const uint stage_pair = tid / 4u;
    const uint stage_k = (tid % 4u) * (uint(KS) / 4u);
    threadgroup half4* x_dst = (threadgroup half4*)(xs + stage_pair * uint(KS) + stage_k);

    for (uint t = 0; t < p.tile_count; ++t) {
        const Qwen4IQMppTile tile = tiles[t];
        if (tid < uint(P)) {
            const uint row = tile.start + min(tid, tile.count - 1u);
            dest[tid] = assign_token[row] * p.D;
            device const float* s = scales + row * blocks;
            float largest = 0.0f;
            for (uint b = 0; b < blocks; ++b) largest = max(largest, s[b]);
            for (uint b = 0; b < blocks; ++b) relative[tid * blocks + b] = s[b] / largest;
            pair_scale[tid] = largest * assign_weight[row];
        }
        device const uint8_t* down = routed.blob[tile.slot] + offs.down_off;
        auto acc = op.get_destination_cooperative_tensor<decltype(a_t), decltype(w_t), float>();
        for (int e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool stage_live = stage_pair < tile.count;
        device const half4* a_row = (device const half4*)(acts + (tile.start + stage_pair) * p.F + stage_k);
        for (uint c = 0; c < p.F / uint(KS); ++c) {
            if (stage_live) {
                const half r = half(relative[stage_pair * blocks + (c * uint(KS)) / uint(kQwen4IQMppRows)]);
                for (uint i = 0; i < kPerThread4; ++i) x_dst[i] = a_row[c * uint(KS) / 4u + i] * r;
            } else {
                for (uint i = 0; i < kPerThread4; ++i) x_dst[i] = half4(0.0h);
            }
            qwen4_gguf_load_tile<B, uint(DR), uint(KS)>(down, row_bytes, row0, p.D, c * uint(KS), wd, tid, 128u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(a_t, w_t, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            const auto pos = acc.get_multidimensional_index(e);
            const uint pr = uint(pos[1]);
            if (pr < tile.count) {
                device float* o = y + dest[pr] + row0 + uint(pos[0]);
                *o += acc[e] * pair_scale[pr];
            }
        }
        // The next pair-tile may add to the same outputs from other threads.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

#define QWEN4_MOE_IQ_MPP_KERNELS(B, S)                                                        \
kernel void qwen4_moe_iq_mpp_gate_up_##S(                                                     \
    device const Qwen4MoEIQRoutedBlobs& routed [[buffer(0)]],                                 \
    constant Qwen4MoEIQOffsets& offs           [[buffer(1)]],                                 \
    device const half* x                       [[buffer(2)]],                                 \
    device half* acts                          [[buffer(3)]],                                 \
    device float* scales                       [[buffer(4)]],                                 \
    constant Qwen4IQMppTile* tiles             [[buffer(5)]],                                 \
    device const uint* assign_token            [[buffer(6)]],                                 \
    constant Qwen4IQMppParams& p               [[buffer(7)]],                                 \
    uint2 tg                                   [[threadgroup_position_in_grid]],              \
    uint tid                                   [[thread_index_in_threadgroup]]) {             \
    threadgroup half xs[kQwen4IQMppPairs * kQwen4IQMppStep];                                  \
    threadgroup half wbuf[2 * kQwen4IQMppRows * kQwen4IQMppStep];                             \
    threadgroup uint tokens[kQwen4IQMppPairs];                                                \
    qwen4_iq_mpp_gate_up<B>(routed, offs, x, acts, scales, tiles, assign_token, p, tg, tid,   \
                            xs, wbuf, tokens);                                                \
}                                                                                             \
kernel void qwen4_moe_iq_mpp_down_##S(                                                        \
    device const Qwen4MoEIQRoutedBlobs& routed [[buffer(0)]],                                 \
    constant Qwen4MoEIQOffsets& offs           [[buffer(1)]],                                 \
    device const half* acts                    [[buffer(2)]],                                 \
    device const float* scales                 [[buffer(3)]],                                 \
    constant Qwen4IQMppTile* tiles             [[buffer(4)]],                                 \
    device const uint* assign_token            [[buffer(5)]],                                 \
    device const float* assign_weight          [[buffer(6)]],                                 \
    device float* y                            [[buffer(7)]],                                 \
    constant Qwen4IQMppParams& p               [[buffer(8)]],                                 \
    uint tg                                    [[threadgroup_position_in_grid]],              \
    uint tid                                   [[thread_index_in_threadgroup]]) {             \
    threadgroup half xs[kQwen4IQMppPairs * kQwen4IQMppDownStep];                              \
    threadgroup half wd[kQwen4IQMppDownRows * kQwen4IQMppDownStep];                               \
    threadgroup float relative[kQwen4IQMppPairs * kQwen4IQMppMaxBlocks];                      \
    threadgroup float pair_scale[kQwen4IQMppPairs];                                           \
    threadgroup uint dest[kQwen4IQMppPairs];                                                  \
    qwen4_iq_mpp_down<B>(routed, offs, acts, scales, tiles, assign_token, assign_weight, y, p, \
                         tg, tid, xs, wd, relative, pair_scale, dest);                        \
}

QWEN4_MOE_IQ_MPP_KERNELS(Qwen4GGUFIQ2XXS, iq2xxs)
QWEN4_MOE_IQ_MPP_KERNELS(Qwen4GGUFIQ2XS, iq2xs)
QWEN4_MOE_IQ_MPP_KERNELS(Qwen4GGUFIQ3XXS, iq3xxs)
QWEN4_MOE_IQ_MPP_KERNELS(Qwen4GGUFIQ3S, iq3s)
QWEN4_MOE_IQ_MPP_KERNELS(Qwen4GGUFIQ2S, iq2s)
QWEN4_MOE_IQ_MPP_KERNELS(Qwen4GGUFIQ1M, iq1m)
#endif
