#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4_deltanet — the Gated DeltaNet mixer core of Qwen4-35B-A3B's linear
// layers (30 of 40), between the four input projections and out_proj.
//
// Spec: docs/QWEN4_PORT.md, "Gated DeltaNet (decode)". CPU reference:
// `Qwen4DeltaNetRef` in TurboFieldfareValidationSupport, which follows
// transformers' `torch_recurrent_gated_delta_rule` step by step.
//
// Three kernels, dispatched in order by `Qwen4GatedDeltaNet` for T tokens:
//
//   1. qwen4_deltanet_conv        causal depthwise conv (kernel 4) over the
//                                  8192 qkv channels + SiLU, then the per-head
//                                  L2 norm of q and k and q *= 1/sqrt(128).
//   2. qwen4_deltanet_recurrent   beta, g, and the gated delta rule over the
//                                  FP32 state, sequential in time, state held
//                                  in registers across all T tokens.
//   3. qwen4_deltanet_gated_norm  o = rms(o) * norm.weight * sigmoid(z).
//
// Decode is T = 1 through the same three kernels. Nothing in the per-token
// arithmetic depends on T, so prefill(T) is bitwise equal to T decode steps.
//
// Layouts (caller contract, duplicated in Qwen4GatedDeltaNet.swift):
//   qkv        [T, 8192]  FP16   q 2048 | k 2048 | v 4096, before the conv
//   z          [T, 4096]  FP16
//   a, b       [T, 32]    FP16
//   conv_w     [8192, 4]  BF16   mlx orientation w[ch, i], i = 3 is current
//   A_log      [32]       BF16
//   dt_bias    [32]       BF16
//   norm_w     [128]      BF16   used as is (not a 1 + w norm)
//   conv_state [3, 8192]  FP16   previous 3 qkv inputs, oldest first. The
//                                inputs are FP16, so FP16 storage is exact.
//   state      [32, 128, 128] FP32   S[v_head][k][v], v contiguous
//   conv_out   [T, 8192]  FP32   scratch: q (normed, scaled) | k (normed) | v
//   o_raw      [T, 4096]  FP32   scratch: core output before the gated norm
//   out        [T, 4096]  FP16   ready for out_proj
//
// v head j reads q/k head j / 2 (repeat_interleave).
//
// Format 2.0 (ISTA's GGUF, docs/QWEN4_ISTA_MIGRATION.md) runs the same math
// through the `_v2` instantiations of kernels 2 and 3:
//   - value heads in llama.cpp's tiled order: v head j reads q/k head
//     j % 16 (GGUF head n = MLX head (n % 16) * 2 + n / 16). The installer
//     keeps that order in every value-head tensor, so nothing is permuted;
//   - ssm_a [32] F32, already -exp(A_log): g = ssm_a * softplus(a + dt_bias);
//   - dt_bias [32] and norm_w [128] F32.
// The BF16 instantiations keep the 1.x names and arithmetic.
//
// The library compiles with fast math; exp/rsqrt are the fast forms. The
// tests bound the effect against the FP32 CPU reference.
// ============================================================================

constant constexpr uint kQwen4DnQKVDim    = 8192;
constant constexpr uint kQwen4DnKeyDim    = 2048;
constant constexpr uint kQwen4DnValueDim  = 4096;
constant constexpr uint kQwen4DnHeadDim   = 128;
constant constexpr uint kQwen4DnVHeads    = 32;
constant constexpr uint kQwen4DnQKBlocks  = 32;   // 16 q heads + 16 k heads

static inline float qwen4_dn_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// torch.nn.functional.softplus (beta 1, threshold 20).
static inline float qwen4_dn_softplus(float x) {
    if (x > 20.0f) { return x; }
    if (x < -15.0f) { return exp(x); }
    return log(1.0f + exp(x));
}

// ----------------------------------------------------------------------------
// 1. Conv step + SiLU + q/k L2 norm.
//
// Grid: 64 threadgroups × 128 threads. Threadgroup `block` owns channels
// [block * 128, block * 128 + 128): blocks 0–15 are q heads, 16–31 k heads,
// 32–63 v heads. Each thread owns one channel, keeps its 3-input history in
// registers across the T tokens, and writes the history back at the end.
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]]
void qwen4_deltanet_conv(
    device const half*   qkv         [[buffer(0)]],
    device const bfloat* conv_w      [[buffer(1)]],
    device       half*   conv_state  [[buffer(2)]],
    device       float*  conv_out    [[buffer(3)]],
    constant     uint&   n_tokens    [[buffer(4)]],
    uint block     [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    // Double-buffered by token parity: one barrier per token is enough,
    // because a simdgroup cannot write parity p again before every simdgroup
    // has passed the next barrier, which follows its reads of parity p.
    threadgroup float partial[2][4];

    const uint ch = block * kQwen4DnHeadDim + tid;
    const float w0 = float(conv_w[ch * 4 + 0]);
    const float w1 = float(conv_w[ch * 4 + 1]);
    const float w2 = float(conv_w[ch * 4 + 2]);
    const float w3 = float(conv_w[ch * 4 + 3]);

    float h0 = float(conv_state[0 * kQwen4DnQKVDim + ch]);
    float h1 = float(conv_state[1 * kQwen4DnQKVDim + ch]);
    float h2 = float(conv_state[2 * kQwen4DnQKVDim + ch]);

    const bool is_qk = block < kQwen4DnQKBlocks;          // uniform per threadgroup
    const float post = block < 16 ? rsqrt(float(kQwen4DnHeadDim)) : 1.0f;

    for (uint t = 0; t < n_tokens; ++t) {
        const float x = float(qkv[t * kQwen4DnQKVDim + ch]);
        float acc = w0 * h0;
        acc = fma(w1, h1, acc);
        acc = fma(w2, h2, acc);
        acc = fma(w3, x, acc);
        float c = acc * qwen4_dn_sigmoid(acc);

        if (is_qk) {
            const uint p = t & 1u;
            const float ss = simd_sum(c * c);
            if (simd_lane == 0) { partial[p][simd_id] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float total = (partial[p][0] + partial[p][1])
                              + (partial[p][2] + partial[p][3]);
            c = (c * rsqrt(total + 1e-6f)) * post;
        }
        conv_out[t * kQwen4DnQKVDim + ch] = c;

        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    conv_state[0 * kQwen4DnQKVDim + ch] = half(h0);
    conv_state[1 * kQwen4DnQKVDim + ch] = half(h1);
    conv_state[2 * kQwen4DnQKVDim + ch] = half(h2);
}

// ----------------------------------------------------------------------------
// 2. Gated delta rule, sequential in time.
//
// Grid: (4, 32) threadgroups × 128 threads. Threadgroup (vt, j) owns v columns
// [vt * 32, vt * 32 + 32) of v head j. Simdgroup `ks` (0–3) owns k rows
// [ks * 32, ks * 32 + 32); lane `l` owns column v = vt * 32 + l. So each
// thread holds 32 state values S[j][ks*32 + i][v] in registers for all T
// tokens, and a simdgroup's loads and stores of one k row are coalesced.
//
// Per token, with s = S * exp(g):
//   mem   = sᵀ k                         (reduced over the 4 simdgroups)
//   delta = (v - mem) * beta
//   S     = s + k ⊗ delta
//   o     = Sᵀ q = sᵀ q + delta * (k · q)
// The last line is algebraically the reference's `(S * q).sum(k)` and lets one
// reduction round per token carry mem, sᵀ q and k · q together.
// ----------------------------------------------------------------------------
//
// W is the type of buffers 3 and 4. kIsta selects format 2.0: buffer 3 is
// ssm_a (-exp(A_log)) instead of A_log, and the value heads are tiled.
template <typename W, bool kIsta>
[[kernel, max_total_threads_per_threadgroup(128)]]
void qwen4_deltanet_recurrent_t(
    device const float*  conv_out    [[buffer(0)]],
    device const half*   a_in        [[buffer(1)]],
    device const half*   b_in        [[buffer(2)]],
    device const W*      a_log       [[buffer(3)]],   // 1.x A_log; 2.0 ssm_a
    device const W*      dt_bias     [[buffer(4)]],
    device       float*  state       [[buffer(5)]],
    device       float*  o_raw       [[buffer(6)]],
    constant     uint&   n_tokens    [[buffer(7)]],
    uint2 tg        [[threadgroup_position_in_grid]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  simd_id   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_mem[2][4][32];
    threadgroup float tg_sq[2][4][32];
    threadgroup float tg_kq[2][4];

    const uint j  = tg.y;
    const uint v  = tg.x * 32 + simd_lane;
    const uint ks = simd_id;
    const uint kh = kIsta ? j % (kQwen4DnQKBlocks / 2) : j / 2;
    const uint k_base = ks * 32;

    device float* s_ptr = state + (j * kQwen4DnHeadDim + k_base) * kQwen4DnHeadDim + v;
    float S[32];
    for (uint i = 0; i < 32; ++i) {
        S[i] = s_ptr[i * kQwen4DnHeadDim];
    }

    // -A, exactly: negation is exact, so 1.x's g rounds as -A * softplus did.
    const float negA = kIsta ? float(a_log[j]) : -exp(float(a_log[j]));
    const float dtb  = float(dt_bias[j]);

    for (uint t = 0; t < n_tokens; ++t) {
        device const float* row = conv_out + t * kQwen4DnQKVDim;
        const float q_l = row[kh * kQwen4DnHeadDim + k_base + simd_lane];
        const float k_l = row[kQwen4DnKeyDim + kh * kQwen4DnHeadDim + k_base + simd_lane];
        const float v_x = row[2 * kQwen4DnKeyDim + j * kQwen4DnHeadDim + v];

        const float g     = negA * qwen4_dn_softplus(float(a_in[t * kQwen4DnVHeads + j]) + dtb);
        const float decay = exp(g);
        const float beta  = qwen4_dn_sigmoid(float(b_in[t * kQwen4DnVHeads + j]));

        float mem = 0.0f;
        float sq  = 0.0f;
        for (uint i = 0; i < 32; ++i) {
            const float kk = simd_shuffle(k_l, ushort(i));
            const float qq = simd_shuffle(q_l, ushort(i));
            const float s  = S[i] * decay;
            S[i] = s;
            mem = fma(s, kk, mem);
            sq  = fma(s, qq, sq);
        }
        const float kq = simd_sum(k_l * q_l);

        const uint p = t & 1u;
        tg_mem[p][ks][simd_lane] = mem;
        tg_sq[p][ks][simd_lane]  = sq;
        if (simd_lane == 0) { tg_kq[p][ks] = kq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float mem_t = (tg_mem[p][0][simd_lane] + tg_mem[p][1][simd_lane])
                          + (tg_mem[p][2][simd_lane] + tg_mem[p][3][simd_lane]);
        const float sq_t  = (tg_sq[p][0][simd_lane] + tg_sq[p][1][simd_lane])
                          + (tg_sq[p][2][simd_lane] + tg_sq[p][3][simd_lane]);
        const float kq_t  = (tg_kq[p][0] + tg_kq[p][1]) + (tg_kq[p][2] + tg_kq[p][3]);

        const float delta = (v_x - mem_t) * beta;
        for (uint i = 0; i < 32; ++i) {
            const float kk = simd_shuffle(k_l, ushort(i));
            S[i] = fma(kk, delta, S[i]);
        }
        if (ks == 0) {
            o_raw[t * kQwen4DnValueDim + j * kQwen4DnHeadDim + v] = fma(delta, kq_t, sq_t);
        }
    }

    for (uint i = 0; i < 32; ++i) {
        s_ptr[i * kQwen4DnHeadDim] = S[i];
    }
}

template [[host_name("qwen4_deltanet_recurrent")]] [[kernel]]
decltype(qwen4_deltanet_recurrent_t<bfloat, false>) qwen4_deltanet_recurrent_t<bfloat, false>;
template [[host_name("qwen4_deltanet_recurrent_v2")]] [[kernel]]
decltype(qwen4_deltanet_recurrent_t<float, true>) qwen4_deltanet_recurrent_t<float, true>;

// ----------------------------------------------------------------------------
// 3. Gated RMS norm per v head: out = x * rsqrt(mean(x²) + eps) * w * sigmoid(z).
//
// Grid: (32, T) threadgroups × 128 threads, one thread per element.
// ----------------------------------------------------------------------------
// W is norm_w's type: bfloat (1.x) or float (2.0, `_v2`).
template <typename W>
[[kernel, max_total_threads_per_threadgroup(128)]]
void qwen4_deltanet_gated_norm_t(
    device const float*  o_raw       [[buffer(0)]],
    device const half*   z           [[buffer(1)]],
    device const W*      norm_w      [[buffer(2)]],
    device       half*   out         [[buffer(3)]],
    constant     float&  eps         [[buffer(4)]],
    uint2 tg        [[threadgroup_position_in_grid]],
    uint2 tid2      [[thread_position_in_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  simd_id   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[4];
    const uint tid = tid2.x;
    const uint idx = tg.y * kQwen4DnValueDim + tg.x * kQwen4DnHeadDim + tid;
    const float x = o_raw[idx];
    const float ss = simd_sum(x * x);
    if (simd_lane == 0) { partial[simd_id] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    const float inv = rsqrt(total / float(kQwen4DnHeadDim) + eps);
    const float y = (x * inv) * float(norm_w[tid]) * qwen4_dn_sigmoid(float(z[idx]));
    out[idx] = half(y);
}

template [[host_name("qwen4_deltanet_gated_norm")]] [[kernel]]
decltype(qwen4_deltanet_gated_norm_t<bfloat>) qwen4_deltanet_gated_norm_t<bfloat>;
template [[host_name("qwen4_deltanet_gated_norm_v2")]] [[kernel]]
decltype(qwen4_deltanet_gated_norm_t<float>) qwen4_deltanet_gated_norm_t<float>;
