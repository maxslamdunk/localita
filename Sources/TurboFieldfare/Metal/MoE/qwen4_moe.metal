#include <metal_stdlib>
using namespace metal;

// Qwen4-35B-A3B routed experts and router (docs/QWEN4_PORT.md).
//
// Every name in this file starts with `qwen4_moe_` / `Qwen4MoE` / `qwen4_router_`
// because all runtime .metal sources are concatenated into one library.
// No function constants are declared here, so no index can collide.
//
// Routed expert blob (one per expert, stride 1,900,544 at D=2048, F=512):
//   gate W  [F, D]  4-bit, rows D/2 B      gate scales/biases [F, D/64] BF16
//   up   W  [F, D]  4-bit                  up   scales/biases [F, D/64] BF16
//   down W  [D, F]  5-bit, rows F*5/8 B    down scales/biases [D, F/64] BF16
// MLX affine packing, group 64, w = q * scale + bias. 4-bit: low nibble first
// within each little-endian word. 5-bit: eight values per five bytes, value j
// at bits [5j, 5j+5) of the 40-bit little-endian integer formed by them.
//
// Load widths (Metal/AGENTS.md): the wrapper requires every blob sub-tensor
// offset to be a multiple of 4 and binds each slot buffer at offset 0, and
// gate/up rows are D/2 bytes with D a multiple of 512, so every gate/up word
// load below is 4-byte aligned. Down rows are 320 B (4-byte aligned) and each
// lane starts at an even byte inside a row, so down uses `ushort` loads.

constant constexpr uint kQwen4MoEGroup = 64;
constant constexpr uint kQwen4MoEMaxSlots = 8;
constant constexpr uint kQwen4MoEDownF = 512;   // down row length the phase-2 lane map assumes

struct Qwen4MoEExpertOffsets {
    uint gate_W_off;
    uint gate_s_off;
    uint gate_b_off;
    uint up_W_off;
    uint up_s_off;
    uint up_b_off;
    uint down_W_off;
    uint down_s_off;
    uint down_b_off;
};

struct Qwen4MoERoutedBlobs {
    device const uint8_t* blob[kQwen4MoEMaxSlots];
};

static inline float qwen4_moe_silu(float v) {
    return v / (1.0f + exp(-v));
}

// Eight 4-bit codes of one little-endian word against eight activations.
static inline float qwen4_moe_dot8_nibbles(uint w, float4 a, float4 b) {
    float d = 0.0f;
    d = fma(float(w & 0xFu), a.x, d);
    d = fma(float((w >> 4) & 0xFu), a.y, d);
    d = fma(float((w >> 8) & 0xFu), a.z, d);
    d = fma(float((w >> 12) & 0xFu), a.w, d);
    d = fma(float((w >> 16) & 0xFu), b.x, d);
    d = fma(float((w >> 20) & 0xFu), b.y, d);
    d = fma(float((w >> 24) & 0xFu), b.z, d);
    d = fma(float(w >> 28), b.w, d);
    return d;
}

// Eight 5-bit codes held in `lo` (bytes 0-3) and `hi` (byte 4) of a pack.
static inline float qwen4_moe_dot8_5bit(uint lo, uint hi, float4 a, float4 b) {
    float d = 0.0f;
    d = fma(float(lo & 31u), a.x, d);
    d = fma(float((lo >> 5) & 31u), a.y, d);
    d = fma(float((lo >> 10) & 31u), a.z, d);
    d = fma(float((lo >> 15) & 31u), a.w, d);
    d = fma(float((lo >> 20) & 31u), b.x, d);
    d = fma(float((lo >> 25) & 31u), b.y, d);
    d = fma(float((lo >> 30) | ((hi & 7u) << 2)), b.z, d);
    d = fma(float((hi >> 3) & 31u), b.w, d);
    return d;
}

static inline float qwen4_moe_sum8(float4 a, float4 b) {
    return (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
}

// One simdgroup computes one gate row and one up row of a 4-bit expert over
// the FP32 input. Per step a lane covers 16 consecutive inputs (8 bytes of
// each weight row), all inside one group of 64. D must be a multiple of 512.
static inline float2 qwen4_moe_int4_gate_up_row(
    device const uint8_t* gW,
    device const bfloat* gS,
    device const bfloat* gB,
    device const uint8_t* uW,
    device const bfloat* uS,
    device const bfloat* uB,
    device const float* x,
    uint row,
    uint D,
    uint lane
) {
    const uint n_groups = D / kQwen4MoEGroup;
    device const uint* g_row = (device const uint*)(gW + row * (D / 2u));
    device const uint* u_row = (device const uint*)(uW + row * (D / 2u));
    device const bfloat* gs_row = gS + row * n_groups;
    device const bfloat* gb_row = gB + row * n_groups;
    device const bfloat* us_row = uS + row * n_groups;
    device const bfloat* ub_row = uB + row * n_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const uint steps = D / 512u;
    for (uint s = 0; s < steps; ++s) {
        const uint word = s * 64u + lane * 2u;      // 4-byte words
        const uint elem = s * 512u + lane * 16u;
        const uint g = elem / kQwen4MoEGroup;
        const uint gw0 = g_row[word];
        const uint gw1 = g_row[word + 1u];
        const uint uw0 = u_row[word];
        const uint uw1 = u_row[word + 1u];
        device const float4* xv = (device const float4*)(x + elem);
        const float4 x0 = xv[0];
        const float4 x1 = xv[1];
        const float4 x2 = xv[2];
        const float4 x3 = xv[3];
        const float xsum = qwen4_moe_sum8(x0, x1) + qwen4_moe_sum8(x2, x3);
        const float g_dot = qwen4_moe_dot8_nibbles(gw0, x0, x1)
                          + qwen4_moe_dot8_nibbles(gw1, x2, x3);
        const float u_dot = qwen4_moe_dot8_nibbles(uw0, x0, x1)
                          + qwen4_moe_dot8_nibbles(uw1, x2, x3);
        g_acc = fma(float(gs_row[g]), g_dot, g_acc);
        g_acc = fma(float(gb_row[g]), xsum, g_acc);
        u_acc = fma(float(us_row[g]), u_dot, u_acc);
        u_acc = fma(float(ub_row[g]), xsum, u_acc);
    }
    return float2(simd_sum(g_acc), simd_sum(u_acc));
}

static inline void qwen4_moe_phase1_row(
    device const Qwen4MoERoutedBlobs& routed,
    constant Qwen4MoEExpertOffsets& offs,
    device const float* x,
    device float* acts,
    uint slot,
    uint f,
    uint D,
    uint F,
    uint lane
) {
    device const uint8_t* base = routed.blob[slot];
    const float2 gu = qwen4_moe_int4_gate_up_row(
        base + offs.gate_W_off,
        (device const bfloat*)(base + offs.gate_s_off),
        (device const bfloat*)(base + offs.gate_b_off),
        base + offs.up_W_off,
        (device const bfloat*)(base + offs.up_s_off),
        (device const bfloat*)(base + offs.up_b_off),
        x, f, D, lane);
    if (lane == 0) acts[slot * F + f] = qwen4_moe_silu(gu.x) * gu.y;
}

// Phase 1, all slots: acts[slot, f] = silu(gate_slot[f] . x) * (up_slot[f] . x).
// Grid: ceil(slot_count * F / 8) threadgroups of 256 threads (8 simdgroups,
// one row each).
kernel void qwen4_moe_phase1_gate_up_silu(
    device const Qwen4MoERoutedBlobs& routed [[buffer(0)]],
    constant Qwen4MoEExpertOffsets& offs [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& F [[buffer(5)]],
    constant uint& slot_count [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint rowg = tg_idx * 8u + sg_idx;
    if (rowg >= slot_count * F) return;
    qwen4_moe_phase1_row(routed, offs, x, acts, rowg / F, rowg % F, D, F, lane);
}

// Phase 1 over a subset of slots (e.g. the cache hits before the misses
// land). active_slots[i] < 8 names the slot; rows of other slots are untouched.
// Grid: ceil(active_count * F / 8) threadgroups of 256 threads.
kernel void qwen4_moe_phase1_gate_up_silu_subset(
    device const Qwen4MoERoutedBlobs& routed [[buffer(0)]],
    constant Qwen4MoEExpertOffsets& offs [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* acts [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& F [[buffer(5)]],
    device const uint* active_slots [[buffer(6)]],
    constant uint& active_count [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint rowg = tg_idx * 8u + sg_idx;
    if (rowg >= active_count * F) return;
    const uint slot = active_slots[rowg / F];
    if (slot >= kQwen4MoEMaxSlots) return;
    qwen4_moe_phase1_row(routed, offs, x, acts, slot, rowg % F, D, F, lane);
}

// Phase 2: y[d] = (accumulate ? y[d] : 0) + sum_slot w[slot] * (down_slot[d] . acts[slot]).
// One threadgroup per output d, one simdgroup per slot (256 threads). F is
// fixed at 512: each lane decodes two 5-bit packs (10 bytes, 16 values), all
// in group lane / 4. A slot whose weight is exactly 0 contributes exactly 0
// and its blob is not read, so a dropped expert may be bound to any buffer.
// The eight partials are summed in slot order: deterministic.
kernel void qwen4_moe_phase2_down5_reduce_k8(
    device const Qwen4MoERoutedBlobs& routed [[buffer(0)]],
    constant Qwen4MoEExpertOffsets& offs [[buffer(1)]],
    device const float* acts [[buffer(2)]],
    device const float* routing_w [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant uint& accumulate [[buffer(6)]],
    uint d [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[kQwen4MoEMaxSlots];
    if (d >= D) return;

    const float w = routing_w[sg_idx];
    float value = 0.0f;
    if (w != 0.0f) {
        device const uint8_t* base = routed.blob[sg_idx];
        constexpr uint row_bytes = kQwen4MoEDownF * 5u / 8u;          // 320
        constexpr uint n_groups = kQwen4MoEDownF / kQwen4MoEGroup;     // 8
        device const ushort* p =
            (device const ushort*)(base + offs.down_W_off + d * row_bytes + lane * 10u);
        const uint h0 = p[0], h1 = p[1], h2 = p[2], h3 = p[3], h4 = p[4];
        const uint lo0 = h0 | (h1 << 16);
        const uint hi0 = h2 & 0xFFu;
        const uint lo1 = (h2 >> 8) | (h3 << 8) | ((h4 & 0xFFu) << 24);
        const uint hi1 = h4 >> 8;

        device const float4* av =
            (device const float4*)(acts + sg_idx * kQwen4MoEDownF + lane * 16u);
        const float4 a0 = av[0];
        const float4 a1 = av[1];
        const float4 a2 = av[2];
        const float4 a3 = av[3];
        const uint g = lane >> 2;
        device const bfloat* dS = (device const bfloat*)(base + offs.down_s_off);
        device const bfloat* dB = (device const bfloat*)(base + offs.down_b_off);
        const float s = float(dS[d * n_groups + g]);
        const float b = float(dB[d * n_groups + g]);
        const float dot = qwen4_moe_dot8_5bit(lo0, hi0, a0, a1)
                        + qwen4_moe_dot8_5bit(lo1, hi1, a2, a3);
        const float asum = qwen4_moe_sum8(a0, a1) + qwen4_moe_sum8(a2, a3);
        value = simd_sum(fma(s, dot, b * asum));
    }
    if (lane == 0) partial[sg_idx] = w * value;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0 && lane == 0) {
        float acc = accumulate != 0u ? y[d] : 0.0f;
        float sum = 0.0f;
        for (uint i = 0; i < kQwen4MoEMaxSlots; ++i) sum += partial[i];
        y[d] = acc + sum;
    }
}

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

// ---------------------------------------------------------------------------
// Prefill: T tokens, a tile of up to 8 experts (one per slot), tokens grouped
// by expert. Assignment lists are compact and slot-major:
//   slot_start[s], slot_count[s]   (uint, 8 each; slot s owns assignment rows
//                                   slot_start[s] ..< slot_start[s] + slot_count[s])
//   assign_token[a]                (uint, token index into x / y)
//   assign_weight[a]               (float, the router weight of that token for that expert)
// A token appears at most once per slot. Weights stay in registers while a
// simdgroup walks its slot's tokens, so each expert row is read once per tile.
// ---------------------------------------------------------------------------

// acts[a, f] = silu(gate_s[f] . x[tok(a)]) * (up_s[f] . x[tok(a)]).
// Grid: (ceil(F / 8), slot_count_total) threadgroups of 256 threads; one
// simdgroup per f row. x is [T, D] float, acts is [assignments, F] float.
kernel void qwen4_moe_prefill_phase1_gate_up_silu(
    device const Qwen4MoERoutedBlobs& routed [[buffer(0)]],
    constant Qwen4MoEExpertOffsets& offs [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* acts [[buffer(3)]],
    device const uint* slot_start [[buffer(4)]],
    device const uint* slot_count [[buffer(5)]],
    device const uint* assign_token [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant uint& F [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint f = tg.x * 8u + sg_idx;
    const uint slot = tg.y;
    if (f >= F || slot >= kQwen4MoEMaxSlots) return;
    const uint count = slot_count[slot];
    if (count == 0u) return;
    const uint start = slot_start[slot];

    device const uint8_t* base = routed.blob[slot];
    const uint n_groups = D / kQwen4MoEGroup;
    device const uint* g_row = (device const uint*)(base + offs.gate_W_off + f * (D / 2u));
    device const uint* u_row = (device const uint*)(base + offs.up_W_off + f * (D / 2u));
    device const bfloat* gs_row = (device const bfloat*)(base + offs.gate_s_off) + f * n_groups;
    device const bfloat* gb_row = (device const bfloat*)(base + offs.gate_b_off) + f * n_groups;
    device const bfloat* us_row = (device const bfloat*)(base + offs.up_s_off) + f * n_groups;
    device const bfloat* ub_row = (device const bfloat*)(base + offs.up_b_off) + f * n_groups;

    // D <= 2048: at most 4 steps of 512 inputs; this lane's words and affine
    // parameters for each step stay in registers across tokens.
    const uint steps = D / 512u;
    uint gw[8], uw[8];
    float gs[4], gb[4], us[4], ub[4];
    for (uint s = 0; s < 4u; ++s) {
        if (s >= steps) break;
        const uint word = s * 64u + lane * 2u;
        const uint g = (s * 512u + lane * 16u) / kQwen4MoEGroup;
        gw[2 * s] = g_row[word]; gw[2 * s + 1] = g_row[word + 1u];
        uw[2 * s] = u_row[word]; uw[2 * s + 1] = u_row[word + 1u];
        gs[s] = float(gs_row[g]); gb[s] = float(gb_row[g]);
        us[s] = float(us_row[g]); ub[s] = float(ub_row[g]);
    }

    for (uint i = 0; i < count; ++i) {
        const uint a = start + i;
        device const float* xt = x + assign_token[a] * D;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint s = 0; s < 4u; ++s) {
            if (s >= steps) break;
            device const float4* xv = (device const float4*)(xt + s * 512u + lane * 16u);
            const float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
            const float xsum = qwen4_moe_sum8(x0, x1) + qwen4_moe_sum8(x2, x3);
            const float g_dot = qwen4_moe_dot8_nibbles(gw[2 * s], x0, x1)
                              + qwen4_moe_dot8_nibbles(gw[2 * s + 1], x2, x3);
            const float u_dot = qwen4_moe_dot8_nibbles(uw[2 * s], x0, x1)
                              + qwen4_moe_dot8_nibbles(uw[2 * s + 1], x2, x3);
            g_acc = fma(gs[s], g_dot, g_acc);
            g_acc = fma(gb[s], xsum, g_acc);
            u_acc = fma(us[s], u_dot, u_acc);
            u_acc = fma(ub[s], xsum, u_acc);
        }
        const float g_tot = simd_sum(g_acc);
        const float u_tot = simd_sum(u_acc);
        if (lane == 0) acts[a * F + f] = qwen4_moe_silu(g_tot) * u_tot;
    }
}

// y[tok, d] += sum over slots s holding tok of w * (down_s[d] . acts[a]).
// One threadgroup per output d, one simdgroup per slot (256 threads). Tokens
// go in batches of 64: every simdgroup writes its batch's weighted values to
// threadgroup memory, then they are added to y slot by slot, so the sum order
// is fixed (y, then slot 0, 1, ..., 7) and no two threads write one element.
// F is fixed at 512. y is [T, D] float and is always accumulated into.
constant constexpr uint kQwen4MoEPrefillBatch = 64;

kernel void qwen4_moe_prefill_phase2_down5(
    device const Qwen4MoERoutedBlobs& routed [[buffer(0)]],
    constant Qwen4MoEExpertOffsets& offs [[buffer(1)]],
    device const float* acts [[buffer(2)]],
    device const uint* slot_start [[buffer(3)]],
    device const uint* slot_count [[buffer(4)]],
    device const uint* assign_token [[buffer(5)]],
    device const float* assign_weight [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    constant uint& max_count [[buffer(9)]],
    uint d [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float vals[kQwen4MoEMaxSlots][kQwen4MoEPrefillBatch];
    if (d >= D) return;

    const uint slot = sg_idx;
    const uint count = slot_count[slot];
    const uint start = slot_start[slot];

    // This lane's 16 down values of row d, decoded once.
    float wq[16];
    float s = 0.0f, b = 0.0f;
    if (count > 0u) {
        device const uint8_t* base = routed.blob[slot];
        constexpr uint row_bytes = kQwen4MoEDownF * 5u / 8u;
        constexpr uint n_groups = kQwen4MoEDownF / kQwen4MoEGroup;
        device const ushort* p =
            (device const ushort*)(base + offs.down_W_off + d * row_bytes + lane * 10u);
        const uint h0 = p[0], h1 = p[1], h2 = p[2], h3 = p[3], h4 = p[4];
        const uint lo0 = h0 | (h1 << 16);
        const uint hi0 = h2 & 0xFFu;
        const uint lo1 = (h2 >> 8) | (h3 << 8) | ((h4 & 0xFFu) << 24);
        const uint hi1 = h4 >> 8;
        for (uint j = 0; j < 6u; ++j) {
            wq[j] = float((lo0 >> (5u * j)) & 31u);
            wq[8u + j] = float((lo1 >> (5u * j)) & 31u);
        }
        wq[6] = float((lo0 >> 30) | ((hi0 & 7u) << 2));
        wq[7] = float((hi0 >> 3) & 31u);
        wq[14] = float((lo1 >> 30) | ((hi1 & 7u) << 2));
        wq[15] = float((hi1 >> 3) & 31u);
        const uint g = lane >> 2;
        s = float(((device const bfloat*)(base + offs.down_s_off))[d * n_groups + g]);
        b = float(((device const bfloat*)(base + offs.down_b_off))[d * n_groups + g]);
    } else {
        for (uint j = 0; j < 16u; ++j) wq[j] = 0.0f;
    }

    for (uint batch = 0; batch < max_count; batch += kQwen4MoEPrefillBatch) {
        const uint n = count > batch ? min(count - batch, kQwen4MoEPrefillBatch) : 0u;
        for (uint i = 0; i < n; ++i) {
            const uint a = start + batch + i;
            device const float4* av = (device const float4*)(acts + a * kQwen4MoEDownF + lane * 16u);
            const float4 a0 = av[0], a1 = av[1], a2 = av[2], a3 = av[3];
            float dot = 0.0f;
            dot = fma(wq[0], a0.x, dot);  dot = fma(wq[1], a0.y, dot);
            dot = fma(wq[2], a0.z, dot);  dot = fma(wq[3], a0.w, dot);
            dot = fma(wq[4], a1.x, dot);  dot = fma(wq[5], a1.y, dot);
            dot = fma(wq[6], a1.z, dot);  dot = fma(wq[7], a1.w, dot);
            dot = fma(wq[8], a2.x, dot);  dot = fma(wq[9], a2.y, dot);
            dot = fma(wq[10], a2.z, dot); dot = fma(wq[11], a2.w, dot);
            dot = fma(wq[12], a3.x, dot); dot = fma(wq[13], a3.y, dot);
            dot = fma(wq[14], a3.z, dot); dot = fma(wq[15], a3.w, dot);
            const float asum = qwen4_moe_sum8(a0, a1) + qwen4_moe_sum8(a2, a3);
            const float v = simd_sum(fma(s, dot, b * asum));
            if (lane == 0) vals[slot][i] = assign_weight[a] * v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sl = 0; sl < kQwen4MoEMaxSlots; ++sl) {
            const uint c = slot_count[sl];
            const uint m = c > batch ? min(c - batch, kQwen4MoEPrefillBatch) : 0u;
            if (tid < m) {
                const uint a = slot_start[sl] + batch + tid;
                device float* dst = y + assign_token[a] * D + d;
                *dst = *dst + vals[sl][tid];
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
}
