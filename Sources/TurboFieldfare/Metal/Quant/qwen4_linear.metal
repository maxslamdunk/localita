#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4_linear — the small glue kernels between the Qwen4 runner's blocks
// (docs/QWEN4_PORT.md). The projections themselves are qwen4_gguf_linear.
//
//   qwen4_embed_bf16_streams   X[t, s, :] = rows[t, :] for all hyper-connection
//                              streams.
//   qwen4_f16_to_f32           widen (the MoE input).
//   qwen4_silu_mul_f16         out = silu(g) * u (shared expert).
//   qwen4_shared_add           y[t, i] += sigmoid(gate[t]) * sd[t, i].
//
// All of them load scalars, so the load-width rule (Metal/AGENTS.md) does not
// constrain their offsets.
// ============================================================================

// Each kernel's comment says what it reads from these fields.
struct Qwen4LinearParams {
    uint m;
    uint n;
    uint t;         // tokens
    uint xStride;
    uint yStride;
};

static inline float qwen4_lin_sigmoid(float v) {
    return 1.0f / (1.0f + precise::exp(-v));
}

// X[t, s, i] = rows[t, i] widened from BF16, for each of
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
