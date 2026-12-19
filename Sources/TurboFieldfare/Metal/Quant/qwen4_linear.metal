#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4_linear — the Qwen4 runner's 8-bit projections over T tokens and the
// small glue kernels between its blocks (docs/QWEN4_PORT.md).
//
//   qwen4_int8_mm_f16          y[t, r] = sum_k W[r, k] x[t, k]; 8-bit affine,
//                              group 64, BF16 scale/bias. One simdgroup per
//                              row, 8 tokens per threadgroup column, so each
//                              weight row is read once per 8 tokens.
//   qwen4_int8_gemv_f16        the same for one token (decode): 16-byte
//                              weight loads, four rows per simdgroup sharing
//                              each load of x.
//   qwen4_embed_int8_streams   X[t, s, :] = dequant8(table[tokens[t]]) for all
//                              hyper-connection streams.
//   qwen4_f16_to_f32           widen (the MoE input).
//   qwen4_silu_mul_f16         out = silu(g) * u (shared expert).
//   qwen4_shared_add           y[t, i] += sigmoid(gate[t]) * sd[t, i].
//
// Weight byte loads in the T-token matmul match `dequant_int8_gemv_simd`: two
// `uchar` loads per lane per group. The one-token GEMV loads `uint4`: every
// resident Qwen4 tensor starts on a 16 KB boundary (`Qwen4ResidentIndexV1`
// rejects anything else), rows are `n` bytes with `n` a multiple of 64, and
// the wrapper falls back to the matmul unless the weight offset is a multiple
// of 16 and x's of 8 (Metal/AGENTS.md, load-width rule).
// ============================================================================

struct Qwen4LinearParams {
    uint m;         // rows of W (outputs per token)
    uint n;         // columns of W (inputs per token), multiple of 64
    uint t;         // tokens
    uint xStride;   // elements between tokens in x
    uint yStride;   // elements between tokens in y
};

constant constexpr uint kQwen4LinGroup = 64;
constant constexpr uint kQwen4LinRowsPerTG = 8;
constant constexpr uint kQwen4LinTokens = 8;

static inline float qwen4_lin_sigmoid(float v) {
    return 1.0f / (1.0f + precise::exp(-v));
}

// Grid: (ceil(m / 8), ceil(t / 8)) threadgroups of 256 threads.
kernel void qwen4_int8_mm_f16(
    device const uchar*  W      [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const half*   x      [[buffer(3)]],
    device       half*   y      [[buffer(4)]],
    constant Qwen4LinearParams& p [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x * kQwen4LinRowsPerTG + sg;
    if (row >= p.m) return;
    const uint t0 = tg.y * kQwen4LinTokens;
    if (t0 >= p.t) return;
    const uint nt = min(kQwen4LinTokens, p.t - t0);
    const uint groups = p.n / kQwen4LinGroup;
    device const uchar*  w = W + ulong(row) * ulong(p.n);
    device const bfloat* s = scales + ulong(row) * ulong(groups);
    device const bfloat* b = biases + ulong(row) * ulong(groups);
    device const half*   xt = x + ulong(t0) * ulong(p.xStride);

    float acc[kQwen4LinTokens];
    for (uint j = 0; j < kQwen4LinTokens; ++j) { acc[j] = 0.0f; }

    for (uint g = 0; g < groups; ++g) {
        const float sc = float(s[g]);
        const float bi = float(b[g]);
        const uint i0 = g * kQwen4LinGroup + lane * 2u;
        const float q0 = float(uint(w[i0]));
        const float q1 = float(uint(w[i0 + 1u]));
        for (uint j = 0; j < kQwen4LinTokens; ++j) {
            if (j < nt) {
                device const half* xr = xt + ulong(j) * ulong(p.xStride);
                const float x0 = float(xr[i0]);
                const float x1 = float(xr[i0 + 1u]);
                acc[j] = fma(sc, q0 * x0 + q1 * x1, acc[j]);
                acc[j] = fma(bi, x0 + x1, acc[j]);
            }
        }
    }
    for (uint j = 0; j < kQwen4LinTokens; ++j) {
        if (j < nt) {
            const float v = simd_sum(acc[j]);
            if (lane == 0) {
                y[ulong(t0 + j) * ulong(p.yStride) + row] = half(v);
            }
        }
    }
}

constant constexpr uint kQwen4GemvRowsPerSG = 4;
constant constexpr uint kQwen4GemvSGs = 2;
constant constexpr uint kQwen4GemvPerLane = 16;

static inline float qwen4_dot_u8x4(uint w, float4 x) {
    return float(w & 0xFFu) * x.x + float((w >> 8) & 0xFFu) * x.y
         + float((w >> 16) & 0xFFu) * x.z + float(w >> 24) * x.w;
}

// y[r] = sum_k W[r, k] x[k] for one token. Each lane takes 16 consecutive
// columns (inside one 64-column group) per step, the simdgroup 512 columns.
// Grid: ceil(m / 8) threadgroups of 64 threads (2 simdgroups × 4 rows).
kernel void qwen4_int8_gemv_f16(
    device const uchar*  W      [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const half*   x      [[buffer(3)]],
    device       half*   y      [[buffer(4)]],
    constant Qwen4LinearParams& p [[buffer(5)]],
    uint  tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row0 = (tg * kQwen4GemvSGs + sg) * kQwen4GemvRowsPerSG;
    if (row0 >= p.m) return;
    const uint groups = p.n / kQwen4LinGroup;
    const uint rows = min(kQwen4GemvRowsPerSG, p.m - row0);

    float acc[kQwen4GemvRowsPerSG] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * kQwen4GemvPerLane; k < p.n; k += 32u * kQwen4GemvPerLane) {
        device const half4* xp = (device const half4*)(x + k);
        const float4 x0 = float4(xp[0]);
        const float4 x1 = float4(xp[1]);
        const float4 x2 = float4(xp[2]);
        const float4 x3 = float4(xp[3]);
        const float xsum = dot(x0 + x1 + x2 + x3, float4(1.0f));
        const uint g = k / kQwen4LinGroup;
        for (uint r = 0; r < kQwen4GemvRowsPerSG; ++r) {
            if (r < rows) {
                const ulong row = ulong(row0 + r);
                const uint4 q = *((device const uint4*)(W + row * ulong(p.n) + k));
                const float d = qwen4_dot_u8x4(q.x, x0) + qwen4_dot_u8x4(q.y, x1)
                              + qwen4_dot_u8x4(q.z, x2) + qwen4_dot_u8x4(q.w, x3);
                const ulong sb = row * ulong(groups) + g;
                acc[r] = fma(float(scales[sb]), d, acc[r]);
                acc[r] = fma(float(biases[sb]), xsum, acc[r]);
            }
        }
    }
    for (uint r = 0; r < kQwen4GemvRowsPerSG; ++r) {
        if (r < rows) {
            const float v = simd_sum(acc[r]);
            if (lane == 0) { y[row0 + r] = half(v); }
        }
    }
}

// X[t, s, i] = q[tok, i] * scale + bias for each of `m` streams; `n` is the
// hidden size. Grid: t * n threads.
kernel void qwen4_embed_int8_streams(
    device const uchar*  W      [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const uint*   tokens [[buffer(3)]],
    device       float*  X      [[buffer(4)]],
    constant Qwen4LinearParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const uint t = gid / p.n;
    const uint i = gid % p.n;
    if (t >= p.t) return;
    const ulong tok = ulong(tokens[t]);
    const uint groups = p.n / kQwen4LinGroup;
    const uint g = i / kQwen4LinGroup;
    const float q = float(uint(W[tok * ulong(p.n) + i]));
    const float v = fma(q, float(scales[tok * groups + g]), float(biases[tok * groups + g]));
    for (uint s = 0; s < p.m; ++s) {
        X[(ulong(t) * p.m + s) * p.n + i] = v;
    }
}

// Format 2.0 (ISTA): X[t, s, i] = rows[t, i] widened from BF16, for each of
// `m` streams. `rows` holds the tokens' embedding rows in token order, read
// from `token_embd.bin` with pread; `n` is the hidden size. Exact. Grid:
// t * n threads.
kernel void qwen4_embed_bf16_streams(
    device const ushort* rows [[buffer(0)]],   // [t, n] BF16
    device       float*  X    [[buffer(1)]],   // [t, m, n]
    constant Qwen4LinearParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint t = gid / p.n;
    const uint i = gid % p.n;
    if (t >= p.t) return;
    const float v = as_type<float>(uint(rows[ulong(t) * p.n + i]) << 16);
    for (uint s = 0; s < p.m; ++s) {
        X[(ulong(t) * p.m + s) * p.n + i] = v;
    }
}

kernel void qwen4_f16_to_f32(
    device const half*  src   [[buffer(0)]],
    device       float* dst   [[buffer(1)]],
    constant uint&      count [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) { dst[gid] = float(src[gid]); }
}

kernel void qwen4_silu_mul_f16(
    device const half* g     [[buffer(0)]],
    device const half* u     [[buffer(1)]],
    device       half* out   [[buffer(2)]],
    constant uint&     count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count) return;
    const float gv = float(g[gid]);
    out[gid] = half(gv * qwen4_lin_sigmoid(gv) * float(u[gid]));
}

// y[t, i] += sigmoid(gate[t * yStride']) * sd[t, i]. `m` = hidden, `t` tokens,
// `xStride` = gate's token stride (elements). Grid: t * m threads.
kernel void qwen4_shared_add(
    device       float* y    [[buffer(0)]],
    device const half*  sd   [[buffer(1)]],
    device const half*  gate [[buffer(2)]],
    constant Qwen4LinearParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint t = gid / p.m;
    const uint i = gid % p.m;
    if (t >= p.t) return;
    const float sg = qwen4_lin_sigmoid(float(gate[ulong(t) * p.xStride]));
    const ulong idx = ulong(t) * p.m + i;
    y[idx] = fma(sg, float(sd[idx]), y[idx]);
}
