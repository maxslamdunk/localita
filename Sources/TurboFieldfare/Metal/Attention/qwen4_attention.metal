#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4_attention — the Qwen4 full-attention pieces around the shared
// attention core (docs/QWEN4_PORT.md, "Full attention").
//
//   qwen4_attn_qk_prep      per head: split q from q_proj's [q 256 | gate 256]
//                           pairs, RMS-norm q and k with their BF16 weights,
//                           partial NeoX RoPE on dims [0, ropeDims) with pairs
//                           (i, i + ropeDims/2), write q (FP16, contiguous)
//                           and append k (normed, roped) and v (raw) to the KV
//                           cache at positions startPosition + t.
//   (attention core)        `Attention` (decode) / `PrefillAttention` (T > 1),
//                           which already handle head_dim 256 with 16 q and 2
//                           kv heads at a runtime scale (1/16 here).
//   qwen4_attn_output_gate  o = attn * sigmoid(gate)  -> FP16 [T, 16 * 256]
//
// KV cache layout (the one `Attention` reads): [position, numKVHeads, headDim]
// FP16, K and V in separate buffers.
// ============================================================================

struct Qwen4AttnParams {
    uint tokenCount;      // T
    uint startPosition;   // absolute position of token 0 (= KV rows already filled)
    uint numQHeads;       // 16
    uint numKVHeads;      // 2
    uint headDim;         // 256
    uint ropeDims;        // 64 (rotated prefix of each head)
    uint qgTokenStride;   // elements between tokens in q_proj output (8192)
    uint kTokenStride;    // elements between tokens in k_proj output (512)
    uint vTokenStride;    // elements between tokens in v_proj output (512)
    uint qOutTokenStride; // elements between tokens in q out (4096)
    uint attnTokenStride; // output gate: elements between tokens in attn (4096)
    uint outTokenStride;  // output gate: elements between tokens in out (4096)
    float ropeTheta;      // 1e7
    float eps;            // 1e-6
};

constant constexpr uint kQwen4AttnMaxHeadDim = 512;
constant constexpr uint kQwen4AttnMaxSimdGroups = 32;

static inline float qwen4_attn_sigmoid(float x) {
    return 1.0f / (1.0f + precise::exp(-x));
}

// One threadgroup per (token, head) with head in [0, numQHeads + numKVHeads):
// heads below numQHeads are q heads, the rest kv heads. Grid:
// T * (numQHeads + numKVHeads) threadgroups, token-major; any width.
// W is the norm weights' type: bfloat (format 1.x, `qwen4_attn_qk_prep`) or
// float (ISTA's 2.0, `qwen4_attn_qk_prep_f32`).
template <typename W>
kernel void qwen4_attn_qk_prep_t(
    device const half*   qg      [[buffer(0)]],   // [T, numQHeads, 2 * headDim]
    device const half*   kIn     [[buffer(1)]],   // [T, numKVHeads, headDim]
    device const half*   vIn     [[buffer(2)]],   // [T, numKVHeads, headDim]
    device const W*      qNorm   [[buffer(3)]],   // [headDim]
    device const W*      kNorm   [[buffer(4)]],   // [headDim]
    device       half*   qOut    [[buffer(5)]],   // [T, numQHeads, headDim]
    device       half*   kCache  [[buffer(6)]],   // [capacity, numKVHeads, headDim]
    device       half*   vCache  [[buffer(7)]],   // [capacity, numKVHeads, headDim]
    constant Qwen4AttnParams& p  [[buffer(8)]],
    uint  tg_id         [[threadgroup_position_in_grid]],
    uint  lid           [[thread_position_in_threadgroup]],
    uint  lsize         [[threads_per_threadgroup]],
    uint  simd_lane_id  [[thread_index_in_simdgroup]],
    uint  simd_group_id [[simdgroup_index_in_threadgroup]],
    uint  simdgroups    [[simdgroups_per_threadgroup]])
{
    threadgroup float row[kQwen4AttnMaxHeadDim];
    threadgroup float scratch[kQwen4AttnMaxSimdGroups];

    const uint headsTotal = p.numQHeads + p.numKVHeads;
    const uint t = tg_id / headsTotal;
    const uint head = tg_id % headsTotal;
    if (t >= p.tokenCount) return;
    const bool isQ = head < p.numQHeads;
    const uint kvh = isQ ? 0u : head - p.numQHeads;
    const uint HD = p.headDim;

    device const half* src = isQ
        ? qg + t * p.qgTokenStride + head * (2u * HD)
        : kIn + t * p.kTokenStride + kvh * HD;

    float acc = 0.0f;
    for (uint i = lid; i < HD; i += lsize) {
        const float v = float(src[i]);
        row[i] = v;
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) { scratch[simd_group_id] = acc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sumSq = 0.0f;
    for (uint g = 0; g < simdgroups; ++g) { sumSq += scratch[g]; }
    const float inv = rsqrt(sumSq / float(HD) + p.eps);

    device const W* w = isQ ? qNorm : kNorm;
    for (uint i = lid; i < HD; i += lsize) {
        row[i] = row[i] * inv * float(w[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pos = p.startPosition + t;
    device half* dst = isQ
        ? qOut + t * p.qOutTokenStride + head * HD
        : kCache + (pos * p.numKVHeads + kvh) * HD;
    const uint halfRope = p.ropeDims / 2u;
    const float position = float(pos);
    for (uint i = lid; i < HD; i += lsize) {
        float y = row[i];
        if (i < p.ropeDims) {
            const uint pair = i < halfRope ? i : i - halfRope;
            const float invFreq = 1.0f / precise::pow(p.ropeTheta,
                                                      float(2u * pair) / float(p.ropeDims));
            const float angle = position * invFreq;
            const float c = precise::cos(angle);
            const float s = precise::sin(angle);
            // rotate_half: [-x2, x1]
            y = i < halfRope
                ? fma(row[i], c, -row[i + halfRope] * s)
                : fma(row[i], c,  row[i - halfRope] * s);
        }
        dst[i] = half(y);
    }

    if (!isQ) {
        device const half* vSrc = vIn + t * p.vTokenStride + kvh * HD;
        device half* vDst = vCache + (pos * p.numKVHeads + kvh) * HD;
        for (uint i = lid; i < HD; i += lsize) {
            vDst[i] = vSrc[i];
        }
    }
}

template [[host_name("qwen4_attn_qk_prep")]] [[kernel]]
decltype(qwen4_attn_qk_prep_t<bfloat>) qwen4_attn_qk_prep_t<bfloat>;
template [[host_name("qwen4_attn_qk_prep_f32")]] [[kernel]]
decltype(qwen4_attn_qk_prep_t<float>) qwen4_attn_qk_prep_t<float>;

// out[t, h*HD + i] = attn[t, h*HD + i] * sigmoid(qg[t, h*2HD + HD + i]).
// Grid: T * numQHeads * headDim threads.
kernel void qwen4_attn_output_gate(
    device const half* attn [[buffer(0)]],   // [T, numQHeads * headDim]
    device const half* qg   [[buffer(1)]],   // [T, numQHeads, 2 * headDim]
    device       half* out  [[buffer(2)]],   // [T, numQHeads * headDim]
    constant Qwen4AttnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint width = p.numQHeads * p.headDim;
    const uint t = gid / width;
    const uint j = gid % width;
    if (t >= p.tokenCount) return;
    const uint h = j / p.headDim;
    const uint i = j % p.headDim;
    const float g = float(qg[t * p.qgTokenStride + h * (2u * p.headDim) + p.headDim + i]);
    const float a = float(attn[t * p.attnTokenStride + j]);
    out[t * p.outTokenStride + j] = half(a * qwen4_attn_sigmoid(g));
}
