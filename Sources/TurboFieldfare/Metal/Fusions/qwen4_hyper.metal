#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4_hyper — Qwen4 hyper-connection pieces around the 8-bit mix GEMVs.
//
// The residual X is 4 streams x 2048, FP32, laid out [T, streams, D]. For one
// hyper-connection (docs/QWEN4_PORT.md, "The forward pass", step 2):
//
//   qwen4_hc_norm          n_s = rms(X_s) * hc_norm[s]       -> n (FP16), inv_rms (FP32)
//   (GEMV, integrator)     d   = W_down · n                  (260 rows, or 256 for the final mixer)
//   qwen4_hc_down_act      a   = silu(d[0:256] / hc)         -> FP16
//   (GEMV, integrator)     u   = W_up · a                    (8192 rows)
//   qwen4_hc_mix           h   = mean_s(sigmoid(u_s) * n_s)  -> FP16 [T, D]
//                          inj = 2 * sigmoid(d[256:260] / hc) -> FP32 [T, streams]
//   (mixer / MoE)          o
//   qwen4_hc_inject_*      X_s += inj_s * o
//
// The mix recomputes n_s from X in FP32 (X * inv_rms * w) rather than reading
// the FP16 copy made for the GEMV, so only the GEMV input is rounded.
// Norm weights are already `1 + w` in both formats (BF16 in 1.x, F32 in
// ISTA's 2.0): plain multiplies.
//
// Every kernel takes a token count T, so prefill reuses the decode kernels.
// ============================================================================

struct Qwen4HCParams {
    uint tokenCount;   // T
    uint hidden;       // D = 2048
    uint streams;      // 4
    uint lowrank;      // 256
    uint dStride;      // row stride of d in elements: 260 (layers) or 256 (final mixer)
    uint oStride;      // row stride of o in elements (inject only)
    uint hasInject;    // mix: 1 writes inj, 0 skips (final mixer)
    float eps;         // 1e-6
};

constant constexpr uint kQwen4HCMaxSimdGroups = 32;

static inline float qwen4_hc_sigmoid(float x) {
    return 1.0f / (1.0f + precise::exp(-x));
}

static inline float qwen4_hc_block_sum(float v,
                                       uint simd_lane_id,
                                       uint simd_group_id,
                                       uint simdgroups,
                                       threadgroup float* scratch) {
    v = simd_sum(v);
    if (simd_lane_id == 0) {
        scratch[simd_group_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < simdgroups; ++g) {
        total += scratch[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// One threadgroup per (token, stream). Grid: T * streams threadgroups.
// W is the norm weight's type: bfloat (format 1.x, `qwen4_hc_norm`) or float
// (format 2.0, ISTA's F32 `hc_*_norm`, `qwen4_hc_norm_f32`).
template <typename W>
kernel void qwen4_hc_norm_t(
    device const float*  X        [[buffer(0)]],   // [T, streams, D]
    device const W*      hcNorm   [[buffer(1)]],   // [streams * D]
    device       half*   nOut     [[buffer(2)]],   // [T, streams * D]
    device       float*  invRms   [[buffer(3)]],   // [T, streams]
    constant Qwen4HCParams& p     [[buffer(4)]],
    uint tg_id         [[threadgroup_position_in_grid]],
    uint lid           [[thread_position_in_threadgroup]],
    uint lsize         [[threads_per_threadgroup]],
    uint simd_lane_id  [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simdgroups    [[simdgroups_per_threadgroup]])
{
    threadgroup float scratch[kQwen4HCMaxSimdGroups];
    const uint t = tg_id / p.streams;
    const uint s = tg_id % p.streams;
    if (t >= p.tokenCount) return;
    const uint rowBase = (t * p.streams + s) * p.hidden;
    device const float* x = X + rowBase;

    float acc = 0.0f;
    for (uint i = lid; i < p.hidden; i += lsize) {
        const float v = x[i];
        acc = fma(v, v, acc);
    }
    const float sumSq = qwen4_hc_block_sum(acc, simd_lane_id, simd_group_id, simdgroups, scratch);
    const float inv = rsqrt(sumSq / float(p.hidden) + p.eps);
    if (lid == 0) {
        invRms[t * p.streams + s] = inv;
    }
    device const W* w = hcNorm + s * p.hidden;
    device half* n = nOut + rowBase;
    for (uint i = lid; i < p.hidden; i += lsize) {
        n[i] = half(x[i] * inv * float(w[i]));
    }
}

template [[host_name("qwen4_hc_norm")]] [[kernel]] decltype(qwen4_hc_norm_t<bfloat>) qwen4_hc_norm_t<bfloat>;
template [[host_name("qwen4_hc_norm_f32")]] [[kernel]] decltype(qwen4_hc_norm_t<float>) qwen4_hc_norm_t<float>;

// a[t, j] = silu(d[t, j] / streams) for j < lowrank. Grid: T * lowrank threads.
kernel void qwen4_hc_down_act(
    device const half* d    [[buffer(0)]],   // [T, dStride]
    device       half* aOut [[buffer(1)]],   // [T, lowrank]
    constant Qwen4HCParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint t = gid / p.lowrank;
    const uint j = gid % p.lowrank;
    if (t >= p.tokenCount) return;
    const float v = float(d[t * p.dStride + j]) / float(p.streams);
    aOut[t * p.lowrank + j] = half(v * qwen4_hc_sigmoid(v));
}

// h[t, i] = mean_s(sigmoid(u[t, s*D + i]) * X[t, s, i] * inv_rms[t, s] * w[s*D + i]).
// Threads i < streams of each token also write inj[t, i] when hasInject != 0.
// Grid: T * D threads. W as in qwen4_hc_norm_t.
template <typename W>
kernel void qwen4_hc_mix_t(
    device const float*  X       [[buffer(0)]],   // [T, streams, D]
    device const W*      hcNorm  [[buffer(1)]],   // [streams * D]
    device const float*  invRms  [[buffer(2)]],   // [T, streams]
    device const half*   up      [[buffer(3)]],   // [T, streams * D]
    device const half*   d       [[buffer(4)]],   // [T, dStride]; read only for inject
    device       half*   hOut    [[buffer(5)]],   // [T, D]
    device       float*  injOut  [[buffer(6)]],   // [T, streams]; written only for inject
    constant Qwen4HCParams& p    [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    const uint t = gid / p.hidden;
    const uint i = gid % p.hidden;
    if (t >= p.tokenCount) return;
    const uint hcDim = p.streams * p.hidden;
    float acc = 0.0f;
    for (uint s = 0; s < p.streams; ++s) {
        const float n = X[t * hcDim + s * p.hidden + i]
            * invRms[t * p.streams + s]
            * float(hcNorm[s * p.hidden + i]);
        const float m = qwen4_hc_sigmoid(float(up[t * hcDim + s * p.hidden + i]));
        acc = fma(m, n, acc);
    }
    hOut[t * p.hidden + i] = half(acc / float(p.streams));
    if (p.hasInject != 0u && i < p.streams) {
        const float v = float(d[t * p.dStride + p.lowrank + i]) / float(p.streams);
        injOut[t * p.streams + i] = 2.0f * qwen4_hc_sigmoid(v);
    }
}

template [[host_name("qwen4_hc_mix")]] [[kernel]] decltype(qwen4_hc_mix_t<bfloat>) qwen4_hc_mix_t<bfloat>;
template [[host_name("qwen4_hc_mix_f32")]] [[kernel]] decltype(qwen4_hc_mix_t<float>) qwen4_hc_mix_t<float>;

// X[t, s, i] += inj[t, s] * o[t, i]. Grid: T * D threads.
kernel void qwen4_hc_inject_f16(
    device       float* X   [[buffer(0)]],   // [T, streams, D]
    device const float* inj [[buffer(1)]],   // [T, streams]
    device const half*  o   [[buffer(2)]],   // [T, oStride]
    constant Qwen4HCParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint t = gid / p.hidden;
    const uint i = gid % p.hidden;
    if (t >= p.tokenCount) return;
    const float ov = float(o[t * p.oStride + i]);
    for (uint s = 0; s < p.streams; ++s) {
        const uint idx = (t * p.streams + s) * p.hidden + i;
        X[idx] = fma(inj[t * p.streams + s], ov, X[idx]);
    }
}

kernel void qwen4_hc_inject_f32(
    device       float* X   [[buffer(0)]],
    device const float* inj [[buffer(1)]],
    device const float* o   [[buffer(2)]],
    constant Qwen4HCParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint t = gid / p.hidden;
    const uint i = gid % p.hidden;
    if (t >= p.tokenCount) return;
    const float ov = o[t * p.oStride + i];
    for (uint s = 0; s < p.streams; ++s) {
        const uint idx = (t * p.streams + s) * p.hidden + i;
        X[idx] = fma(inj[t * p.streams + s], ov, X[idx]);
    }
}

// X[t, s, i] = e[t, i] for every stream (after the embedding lookup).
// Grid: T * D threads. `oStride` is e's row stride.
kernel void qwen4_hc_broadcast_f16(
    device const half*  e [[buffer(0)]],   // [T, oStride]
    device       float* X [[buffer(1)]],   // [T, streams, D]
    constant Qwen4HCParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint t = gid / p.hidden;
    const uint i = gid % p.hidden;
    if (t >= p.tokenCount) return;
    const float v = float(e[t * p.oStride + i]);
    for (uint s = 0; s < p.streams; ++s) {
        X[(t * p.streams + s) * p.hidden + i] = v;
    }
}
