#include <metal_stdlib>
using namespace metal;

// Qwen4-35B-A3B router (docs/QWEN4_PORT.md): the BF16 logits and the top 8
// with their softmax. The routed experts are `qwen4_moe_iq.metal`'s.
//
// Every name in this file starts with `qwen4_router_` because all runtime
// .metal sources are concatenated into one library. No function constants
// are declared here, so no index can collide.
//
// Until 2026-12-20 these two kernels shared `qwen4_moe.metal` with the MLX
// affine routed-expert kernels, which format 2.0 retired; they moved here
// unchanged.

// Router logits: logits[e] = W[e, :] . x, BF16 weights [E, D] row-major, FP32
// input and output. One simdgroup per expert, 8 per threadgroup (256 threads).
// Requires D % 128 == 0 and an 8-byte-aligned weight offset (bfloat4 loads).
kernel void qwen4_router_logits_bf16(
    device const bfloat* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant uint& num_experts [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint e = tg_idx * 8u + sg_idx;
    if (e >= num_experts) return;
    device const bfloat* row = W + e * D;
    float acc = 0.0f;
    for (uint i = lane * 4u; i < D; i += 128u) {
        const float4 w = float4(*((device const bfloat4*)(row + i)));
        const float4 xv = *((device const float4*)(x + i));
        acc += dot(w, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0) logits[e] = acc;
}

// Top 8 of num_experts (8..256) logits, then the softmax of those 8 (equal to
// the full softmax renormalised over the top 8). Ties go to the lower index.
// Outputs are in descending logit order: out_idx uint32[8], out_w float[8].
// Grid: one threadgroup of 32 threads.
kernel void qwen4_router_topk8_softmax(
    device const float* logits [[buffer(0)]],
    device uint* out_idx [[buffer(1)]],
    device float* out_w [[buffer(2)]],
    constant uint& num_experts [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float v[8];
    for (uint i = 0; i < 8u; ++i) {
        const uint e = lane + 32u * i;
        v[i] = e < num_experts ? logits[e] : -INFINITY;
    }
    uint taken = 0u;
    float top_v[8];
    uint top_e[8];
    for (uint k = 0; k < 8u; ++k) {
        float best = -INFINITY;
        uint best_e = 0xFFFFFFFFu;
        uint best_i = 8u;
        for (uint i = 0; i < 8u; ++i) {
            const uint e = lane + 32u * i;
            if (e >= num_experts || ((taken >> i) & 1u) != 0u) continue;
            if (best_i == 8u || v[i] > best) {
                best = v[i];
                best_e = e;
                best_i = i;
            }
        }
        const float m = simd_max(best);
        const uint cand = (best_i < 8u && best == m) ? best_e : 0xFFFFFFFFu;
        const uint win = simd_min(cand);
        if (best_i < 8u && best_e == win) taken |= (1u << best_i);
        top_v[k] = m;
        top_e[k] = win;
    }
    if (lane == 0) {
        const float m = top_v[0];
        float ex[8];
        float sum = 0.0f;
        for (uint k = 0; k < 8u; ++k) {
            ex[k] = precise::exp(top_v[k] - m);
            sum += ex[k];
        }
        for (uint k = 0; k < 8u; ++k) {
            out_idx[k] = top_e[k];
            out_w[k] = ex[k] / sum;
        }
    }
}
