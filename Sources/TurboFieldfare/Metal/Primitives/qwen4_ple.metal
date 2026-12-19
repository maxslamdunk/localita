#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4_ple — the Qwen4 n-gram PLE (layer 1) around its two 8-bit GEMVs
// (docs/QWEN4_PORT.md, "n-gram PLE").
//
//   (CPU)                  hash token history -> 16 row ids per token, copy
//                          each 72 B record (64 B 4-bit weights | 2 BF16
//                          scales | 2 BF16 biases) into `rows` [T, 16, 72 B]
//   qwen4_ple_dequant_rows e = concat_h dequant4(rows[t, h])   -> FP16 [T, 2048]
//   (GEMVs, integrator)    key = W_key e (FP16 [T, 8192]), value = W_value e (FP16 [T, 2048])
//   qwen4_ple_gate         per (t, s): kn = rms(key_s) * norm_key_s,
//                          qn = rms(X_s) * norm_query_s,
//                          g = dot(kn, qn) / sqrt(D), g = sign(g) sqrt(max(|g|, 1e-6)),
//                          sg = sigmoid(g); and the rms factor of gv_s = sg * value:
//                          ginv = rsqrt(mean(gv_s^2) + eps).  -> coef [T, streams, 2] FP32
//   qwen4_ple_conv_add     per channel ch = s*D + i, over the T tokens in order:
//                          gv = sg * value[i], gvn = gv * ginv * norm_conv[ch],
//                          c = silu(sum_k w[ch, k] * gvn[t - dil * (K - 1 - k)]),
//                          X[t, ch] += gv + c; then the conv state keeps the last
//                          (K - 1) * dil = 9 gvn inputs per channel.
//
// gv and gvn are never stored: both are recomputed from value and the two
// per-(t, s) scalars, so the prefill scratch is 8 floats per token.
// Conv state layout: [9, streams * D] FP32, slot 0 the oldest input, zero at
// the start of a sequence.
// ============================================================================

struct Qwen4PLEParams {
    uint tokenCount;   // T
    uint hidden;       // D = 2048
    uint streams;      // 4
    uint heads;        // 16 n-gram heads
    uint headDim;      // 128 values per head
    uint recordBytes;  // 72
    uint keyStride;    // elements between tokens in key (8192)
    uint valueStride;  // elements between tokens in value (2048)
    uint kernelSize;   // 4
    uint dilation;     // 3
    float eps;         // 1e-6
    float gateFloor;   // 1e-6
};

constant constexpr uint kQwen4PLEMaxSimdGroups = 32;
constant constexpr uint kQwen4PLEMaxState = 16;   // (kernelSize - 1) * dilation <= 16

static inline float qwen4_ple_sigmoid(float x) {
    return 1.0f / (1.0f + precise::exp(-x));
}

// e[t, h*headDim + j] = q * scale[g] + bias[g], g = j / 64.
// 4-bit values are MLX-packed: value j is the (j & 1) nibble (low first) of
// byte j / 2. Grid: T * heads * headDim threads.
kernel void qwen4_ple_dequant_rows(
    device const uchar* rows [[buffer(0)]],   // [T, heads, recordBytes]
    device       half*  eOut [[buffer(1)]],   // [T, heads * headDim]
    constant Qwen4PLEParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint width = p.heads * p.headDim;
    const uint t = gid / width;
    const uint c = gid % width;
    if (t >= p.tokenCount) return;
    const uint h = c / p.headDim;
    const uint j = c % p.headDim;
    device const uchar* rec = rows + (t * p.heads + h) * p.recordBytes;
    const uint weightBytes = p.headDim / 2u;
    const uint groups = p.headDim / 64u;
    // Records are 72 B, so the BF16 fields stay 2-byte aligned.
    device const bfloat* scales = (device const bfloat*)(rec + weightBytes);
    device const bfloat* biases = scales + groups;
    const uchar b = rec[j >> 1];
    const uint q = (j & 1u) ? uint(b >> 4) : uint(b & 0x0F);
    const uint g = j / 64u;
    eOut[t * width + c] = half(fma(float(q), float(scales[g]), float(biases[g])));
}

// Format 2.0 (ISTA): each row is GGUF Q8_0, headDim / 32 blocks of
// d (FP16) | qs[32] (int8), 136 B for 128 values, as `ngram.bin` stores it.
// e[t, h*headDim + j] = d * qs[j], decoded by qwen4_gguf_loader.metal's
// Qwen4GGUFQ8_0 (exact in FP32, rounded once to FP16). Rows are 136 B, so
// every block stays 2-byte aligned. One thread per 16 values. Grid:
// T * heads * headDim / 16 threads. recordBytes is the row's 136.
kernel void qwen4_ple_dequant_rows_q8_0(
    device const uchar* rows [[buffer(0)]],   // [T, heads, recordBytes]
    device       half*  eOut [[buffer(1)]],   // [T, heads * headDim]
    constant Qwen4PLEParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint width = p.heads * p.headDim;
    const uint chunksPerHead = p.headDim / 16u;
    const uint t = gid / (p.heads * chunksPerHead);
    if (t >= p.tokenCount) return;
    const uint h = (gid / chunksPerHead) % p.heads;
    const uint c = gid % chunksPerHead;   // 16-value chunk within the head
    device const uchar* row = rows + (t * p.heads + h) * p.recordBytes;
    float4 v[4];
    Qwen4GGUFQ8_0::decode16(row + (c / 2u) * Qwen4GGUFQ8_0::kBytes, c % 2u, v);
    device half* out = eOut + t * width + h * p.headDim + c * 16u;
    for (uint i = 0; i < 4u; ++i) {
        out[4u * i + 0u] = half(v[i].x);
        out[4u * i + 1u] = half(v[i].y);
        out[4u * i + 2u] = half(v[i].z);
        out[4u * i + 3u] = half(v[i].w);
    }
}

// One threadgroup per (token, stream). Grid: T * streams threadgroups.
// W is the norm weights' type: bfloat (format 1.x) or float (ISTA's 2.0,
// `qwen4_ple_gate_f32`).
template <typename W>
kernel void qwen4_ple_gate_t(
    device const half*   key       [[buffer(0)]],   // [T, keyStride]; stream s at s * D
    device const half*   value     [[buffer(1)]],   // [T, valueStride]
    device const float*  X         [[buffer(2)]],   // [T, streams, D]
    device const W*      normKey   [[buffer(3)]],   // [streams * D]
    device const W*      normQuery [[buffer(4)]],   // [streams * D]
    device       float*  coef      [[buffer(5)]],   // [T, streams, 2] = (sigmoid(gate), ginv)
    constant Qwen4PLEParams& p     [[buffer(6)]],
    uint tg_id         [[threadgroup_position_in_grid]],
    uint lid           [[thread_position_in_threadgroup]],
    uint lsize         [[threads_per_threadgroup]],
    uint simd_lane_id  [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simdgroups    [[simdgroups_per_threadgroup]])
{
    threadgroup float4 scratch[kQwen4PLEMaxSimdGroups];
    const uint t = tg_id / p.streams;
    const uint s = tg_id % p.streams;
    if (t >= p.tokenCount) return;
    const uint D = p.hidden;
    device const half*  k = key + t * p.keyStride + s * D;
    device const half*  v = value + t * p.valueStride;
    device const float* x = X + (t * p.streams + s) * D;
    device const W* nk = normKey + s * D;
    device const W* nq = normQuery + s * D;

    // (sum k^2, sum x^2, sum (k nk)(x nq), sum v^2)
    float4 acc = float4(0.0f);
    for (uint i = lid; i < D; i += lsize) {
        const float kv = float(k[i]);
        const float xv = x[i];
        const float vv = float(v[i]);
        acc.x = fma(kv, kv, acc.x);
        acc.y = fma(xv, xv, acc.y);
        acc.z = fma(kv * float(nk[i]), xv * float(nq[i]), acc.z);
        acc.w = fma(vv, vv, acc.w);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) { scratch[simd_group_id] = acc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0) return;
    float4 tot = float4(0.0f);
    for (uint g = 0; g < simdgroups; ++g) { tot += scratch[g]; }
    const float kinv = rsqrt(tot.x / float(D) + p.eps);
    const float qinv = rsqrt(tot.y / float(D) + p.eps);
    float gate = tot.z * kinv * qinv / sqrt(float(D));
    gate = sign(gate) * sqrt(max(fabs(gate), p.gateFloor));
    const float sg = qwen4_ple_sigmoid(gate);
    const float meanGv2 = sg * sg * (tot.w / float(D));
    const float ginv = rsqrt(meanGv2 + p.eps);
    coef[(t * p.streams + s) * 2u + 0u] = sg;
    coef[(t * p.streams + s) * 2u + 1u] = ginv;
}

template [[host_name("qwen4_ple_gate")]] [[kernel]] decltype(qwen4_ple_gate_t<bfloat>) qwen4_ple_gate_t<bfloat>;
template [[host_name("qwen4_ple_gate_f32")]] [[kernel]] decltype(qwen4_ple_gate_t<float>) qwen4_ple_gate_t<float>;

// One thread per channel (streams * D threads). Walks the T tokens in order,
// so prefill and decode share it and the state update needs no second pass.
// W is `norm_conv`'s type, as in qwen4_ple_gate_t; the conv weight is BF16
// in both formats.
template <typename W>
kernel void qwen4_ple_conv_add_t(
    device const half*   value    [[buffer(0)]],   // [T, valueStride]
    device const float*  coef     [[buffer(1)]],   // [T, streams, 2]
    device const W*      normConv [[buffer(2)]],   // [streams * D]
    device const bfloat* convW    [[buffer(3)]],   // [streams * D, kernelSize] (mlx [C, K, 1])
    device       float*  state    [[buffer(4)]],   // [(K-1)*dil, streams * D], slot 0 oldest
    device       float*  X        [[buffer(5)]],   // [T, streams, D]
    constant Qwen4PLEParams& p    [[buffer(6)]],
    uint ch [[thread_position_in_grid]])
{
    const uint D = p.hidden;
    const uint C = p.streams * D;
    if (ch >= C) return;
    const uint s = ch / D;
    const uint i = ch % D;
    const uint K = p.kernelSize;
    const uint dil = p.dilation;
    const uint stateLen = (K - 1u) * dil;
    const float nc = float(normConv[ch]);

    float old[kQwen4PLEMaxState];
    for (uint j = 0; j < stateLen; ++j) { old[j] = state[j * C + ch]; }

    for (uint t = 0; t < p.tokenCount; ++t) {
        float acc = 0.0f;
        for (uint k = 0; k < K; ++k) {
            const int src = int(t) - int(dil * (K - 1u - k));
            float in;
            if (src >= 0) {
                const uint u = uint(src);
                const float sg = coef[(u * p.streams + s) * 2u + 0u];
                const float gi = coef[(u * p.streams + s) * 2u + 1u];
                in = sg * float(value[u * p.valueStride + i]) * gi * nc;
            } else {
                in = old[int(stateLen) + src];
            }
            acc = fma(float(convW[ch * K + k]), in, acc);
        }
        const float c = acc * qwen4_ple_sigmoid(acc);
        const float gv = coef[(t * p.streams + s) * 2u + 0u] * float(value[t * p.valueStride + i]);
        const uint xi = t * C + ch;
        X[xi] = X[xi] + gv + c;
    }

    // New state slot j holds the input at position T - stateLen + j.
    for (uint j = 0; j < stateLen; ++j) {
        const int src = int(p.tokenCount) - int(stateLen) + int(j);
        float in;
        if (src >= 0) {
            const uint u = uint(src);
            const float sg = coef[(u * p.streams + s) * 2u + 0u];
            const float gi = coef[(u * p.streams + s) * 2u + 1u];
            in = sg * float(value[u * p.valueStride + i]) * gi * nc;
        } else {
            in = old[int(stateLen) + src];
        }
        state[j * C + ch] = in;
    }
}

template [[host_name("qwen4_ple_conv_add")]] [[kernel]]
decltype(qwen4_ple_conv_add_t<bfloat>) qwen4_ple_conv_add_t<bfloat>;
template [[host_name("qwen4_ple_conv_add_f32")]] [[kernel]]
decltype(qwen4_ple_conv_add_t<float>) qwen4_ple_conv_add_t<float>;
