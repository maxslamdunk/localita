#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4_indexer — Qwen4's sparse attention (QSA) on full-attention layers
// (docs/QWEN4_PORT.md, "Sparse attention past 2,051 tokens").
//
// The query at absolute position p sees C = (p + 1) / 4 complete 4-token
// blocks plus an unfinished tail. While C <= 512 it attends to everything
// (dense causal, the existing kernels). Past that it attends to the 512
// best-scoring blocks plus the tail.
//
//   qwen4_idx_prep        per token: 4 query heads rope(rms(q) * qNorm, p)
//                         -> FP32; the raw key (5th head) -> rawK[p] (FP16).
//   qwen4_idx_blocks      per newly complete block b:
//                         rope(rms(mean(rawK[4b ..< 4b+4])) * kNorm, 4b)
//                         -> blockK[b] (FP32).
//   qwen4_idx_scores      score[t, b] = sum_h relu(q_h . blockK[b]) / sqrt(128)
//                         for the sparse rows only.
//   qwen4_idx_select      per sparse row: the top 512 blocks, ascending; ties
//                         at the cut-off go to the lower index. Dense rows get
//                         the marker 0xFFFFFFFF in selCount.
//   qwen4_attn_prefill_sparse   the tiled causal prefill loop over a row's
//                         selected keys (or all keys, for a dense row).
//   qwen4_attn_gather_kv  decode: copies the one query's selected K/V rows
//                         into contiguous scratch for the split-KV decode
//                         kernel.
//
// RoPE matches qwen4_attn_qk_prep: NeoX pairs (i, i + ropeDims/2) on dims
// [0, ropeDims), FP32 angles.
// ============================================================================

struct Qwen4IndexerParams {
    uint tokenCount;      // T
    uint startPosition;   // absolute position of token 0
    uint numHeads;        // 4 query heads
    uint headDim;         // 128
    uint qkTokenStride;   // elements between tokens of index_qk_proj output (640)
    uint ropeDims;        // 64
    uint blockSize;       // 4
    uint budgetBlocks;    // 512
    uint scoreRowStride;  // elements between rows of the score matrix
    uint firstBlock;      // qwen4_idx_blocks: first block to summarise
    uint blockCount;      // qwen4_idx_blocks: blocks to summarise
    float ropeTheta;      // 1e7
    float eps;            // 1e-6
};

struct Qwen4SparseAttnParams {
    uint startPosition;   // absolute position of query 0
    uint queryCount;      // T
    uint headDim;         // 256
    uint numQHeads;       // 16
    uint numKVHeads;      // 2
    uint kvTokenStride;   // elements per KV row (512)
    uint qTokenStride;    // elements between query rows (4096)
    uint oTokenStride;    // elements between output rows (4096)
    uint blockSize;       // 4
    uint budgetBlocks;    // 512
    float scale;          // 1/16
};

constant constexpr uint kQwen4IdxMaxHeadDim = 256;
constant constexpr uint kQwen4IdxMaxSimdGroups = 32;
constant constexpr uint kQwen4IdxDense = 0xFFFFFFFFu;

static inline float qwen4_idx_rope(threadgroup const float* row, uint i, uint ropeDims,
                                   float position, float theta) {
    float y = row[i];
    if (i < ropeDims) {
        const uint halfRope = ropeDims / 2u;
        const uint pair = i < halfRope ? i : i - halfRope;
        const float invFreq = 1.0f / precise::pow(theta, float(2u * pair) / float(ropeDims));
        const float angle = position * invFreq;
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        y = i < halfRope
            ? fma(row[i], c, -row[i + halfRope] * s)
            : fma(row[i], c,  row[i - halfRope] * s);
    }
    return y;
}

// Sum of `v` over the threadgroup. Ends with a barrier, so `scratch` may be
// reused right after.
static inline float qwen4_idx_tg_sum(float v, uint lane, uint sg, uint sgs,
                                     threadgroup float* scratch) {
    const float s = simd_sum(v);
    if (lane == 0u) { scratch[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < sgs; ++g) { total += scratch[g]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

static inline uint qwen4_idx_tg_sum_u(uint v, uint lane, uint sg, uint sgs,
                                      threadgroup uint* scratch) {
    const uint s = simd_sum(v);
    if (lane == 0u) { scratch[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0u;
    for (uint g = 0; g < sgs; ++g) { total += scratch[g]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Exclusive prefix sum of `v` in thread order.
static inline uint qwen4_idx_tg_exclusive_u(uint v, uint lane, uint sg,
                                            threadgroup uint* scratch) {
    const uint inSimd = simd_prefix_exclusive_sum(v);
    const uint simdTotal = simd_sum(v);
    if (lane == 0u) { scratch[sg] = simdTotal; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = 0u;
    for (uint g = 0; g < sg; ++g) { before += scratch[g]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return before + inSimd;
}

// One threadgroup per (token, head), head in [0, numHeads]: heads below
// numHeads are queries, head numHeads is the raw key. Grid:
// T * (numHeads + 1) threadgroups, token-major; any width. W is the norm
// weight's type: bfloat (format 1.x) or float (ISTA's 2.0, `_f32`).
template <typename W>
kernel void qwen4_idx_prep_t(
    device const half*   qk     [[buffer(0)]],   // [T, (numHeads + 1) * headDim]
    device const W*      qNorm  [[buffer(1)]],   // [headDim]
    device       float*  qOut   [[buffer(2)]],   // [T, numHeads, headDim]
    device       half*   rawK   [[buffer(3)]],   // [capacity, headDim]
    constant Qwen4IndexerParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint sgs   [[simdgroups_per_threadgroup]])
{
    threadgroup float row[kQwen4IdxMaxHeadDim];
    threadgroup float scratch[kQwen4IdxMaxSimdGroups];

    const uint headsTotal = p.numHeads + 1u;
    const uint t = tg_id / headsTotal;
    const uint head = tg_id % headsTotal;
    if (t >= p.tokenCount) return;
    const uint HD = p.headDim;
    device const half* src = qk + t * p.qkTokenStride + head * HD;
    const uint pos = p.startPosition + t;

    if (head == p.numHeads) {
        device half* dst = rawK + pos * HD;
        for (uint i = lid; i < HD; i += lsize) { dst[i] = src[i]; }
        return;
    }

    float acc = 0.0f;
    for (uint i = lid; i < HD; i += lsize) {
        const float v = float(src[i]);
        row[i] = v;
        acc = fma(v, v, acc);
    }
    const float inv = rsqrt(qwen4_idx_tg_sum(acc, lane, sg, sgs, scratch) / float(HD) + p.eps);
    for (uint i = lid; i < HD; i += lsize) { row[i] = row[i] * inv * float(qNorm[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = qOut + (t * p.numHeads + head) * HD;
    for (uint i = lid; i < HD; i += lsize) {
        dst[i] = qwen4_idx_rope(row, i, p.ropeDims, float(pos), p.ropeTheta);
    }
}

template [[host_name("qwen4_idx_prep")]] [[kernel]] decltype(qwen4_idx_prep_t<bfloat>) qwen4_idx_prep_t<bfloat>;
template [[host_name("qwen4_idx_prep_f32")]] [[kernel]] decltype(qwen4_idx_prep_t<float>) qwen4_idx_prep_t<float>;

// One threadgroup per block in [firstBlock, firstBlock + blockCount); any
// width. W as in qwen4_idx_prep_t.
template <typename W>
kernel void qwen4_idx_blocks_t(
    device const half*   rawK   [[buffer(0)]],   // [capacity, headDim]
    device const W*      kNorm  [[buffer(1)]],   // [headDim]
    device       float*  blockK [[buffer(2)]],   // [capacity / blockSize, headDim]
    constant Qwen4IndexerParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint sgs   [[simdgroups_per_threadgroup]])
{
    threadgroup float row[kQwen4IdxMaxHeadDim];
    threadgroup float scratch[kQwen4IdxMaxSimdGroups];
    if (tg_id >= p.blockCount) return;
    const uint b = p.firstBlock + tg_id;
    const uint HD = p.headDim;
    const uint first = b * p.blockSize;

    float acc = 0.0f;
    for (uint i = lid; i < HD; i += lsize) {
        float s = 0.0f;
        for (uint j = 0; j < p.blockSize; ++j) { s += float(rawK[(first + j) * HD + i]); }
        const float m = s / float(p.blockSize);
        row[i] = m;
        acc = fma(m, m, acc);
    }
    const float inv = rsqrt(qwen4_idx_tg_sum(acc, lane, sg, sgs, scratch) / float(HD) + p.eps);
    for (uint i = lid; i < HD; i += lsize) { row[i] = row[i] * inv * float(kNorm[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = blockK + b * HD;
    for (uint i = lid; i < HD; i += lsize) {
        dst[i] = qwen4_idx_rope(row, i, p.ropeDims, float(first), p.ropeTheta);
    }
}

template [[host_name("qwen4_idx_blocks")]] [[kernel]] decltype(qwen4_idx_blocks_t<bfloat>) qwen4_idx_blocks_t<bfloat>;
template [[host_name("qwen4_idx_blocks_f32")]] [[kernel]] decltype(qwen4_idx_blocks_t<float>) qwen4_idx_blocks_t<float>;

// One SIMD group per (row, block). Grid: (ceil(maxBlocks / simdgroups), T)
// threadgroups of whole SIMD groups. Dense rows and blocks a row cannot see
// are skipped and left unwritten.
kernel void qwen4_idx_scores(
    device const float* q      [[buffer(0)]],   // [T, numHeads, headDim]
    device const float* blockK [[buffer(1)]],   // [blocks, headDim]
    device       float* scores [[buffer(2)]],   // [T, scoreRowStride]
    constant Qwen4IndexerParams& p [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  sgs  [[simdgroups_per_threadgroup]])
{
    const uint t = tg.y;
    if (t >= p.tokenCount) return;
    const uint complete = (p.startPosition + t + 1u) / p.blockSize;
    if (complete <= p.budgetBlocks) return;
    const uint b = tg.x * sgs + sg;
    if (b >= complete) return;
    const uint HD = p.headDim;
    device const float* k = blockK + b * HD;
    float total = 0.0f;
    for (uint h = 0; h < p.numHeads; ++h) {
        device const float* qh = q + (t * p.numHeads + h) * HD;
        float d = 0.0f;
        for (uint i = lane; i < HD; i += 32u) { d = fma(qh[i], k[i], d); }
        d = simd_sum(d);
        total += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0u) {
        scores[t * p.scoreRowStride + b] = total * rsqrt(float(HD));
    }
}

// One threadgroup per row, up to 1024 threads. Finds the 512th-largest score
// by a bitwise search over its bits (scores are >= 0, so their bit patterns
// order like the values), keeps every block above it and the lowest-index
// blocks equal to it, and writes them ascending.
kernel void qwen4_idx_select(
    device const float* scores   [[buffer(0)]],   // [T, scoreRowStride]
    device       uint*  sel      [[buffer(1)]],   // [T, budgetBlocks]
    device       uint*  selCount [[buffer(2)]],   // [T]
    constant Qwen4IndexerParams& p [[buffer(3)]],
    uint t     [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint sgs   [[simdgroups_per_threadgroup]])
{
    threadgroup uint scratch[kQwen4IdxMaxSimdGroups];
    if (t >= p.tokenCount) return;
    const uint n = (p.startPosition + t + 1u) / p.blockSize;
    const uint K = p.budgetBlocks;
    if (n <= K) {
        if (lid == 0u) { selCount[t] = kQwen4IdxDense; }
        return;
    }
    device const float* row = scores + t * p.scoreRowStride;
    const uint per = (n + lsize - 1u) / lsize;
    const uint lo = min(n, lid * per);
    const uint hi = min(n, lo + per);

    // NaN and -0 read as 0.
    #define QWEN4_IDX_KEY(i) (row[(i)] > 0.0f ? as_type<uint>(row[(i)]) : 0u)

    uint res = 0u;
    for (int bit = 30; bit >= 0; --bit) {
        const uint cand = res | (1u << uint(bit));
        uint c = 0u;
        for (uint i = lo; i < hi; ++i) { c += QWEN4_IDX_KEY(i) >= cand ? 1u : 0u; }
        if (qwen4_idx_tg_sum_u(c, lane, sg, sgs, scratch) >= K) { res = cand; }
    }

    uint gt = 0u, tie = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint k = QWEN4_IDX_KEY(i);
        gt += k > res ? 1u : 0u;
        tie += k == res ? 1u : 0u;
    }
    const uint needTies = K - qwen4_idx_tg_sum_u(gt, lane, sg, sgs, scratch);
    const uint tieBefore = qwen4_idx_tg_exclusive_u(tie, lane, sg, scratch);
    const uint takeTies = tieBefore >= needTies ? 0u : min(tie, needTies - tieBefore);
    uint offset = qwen4_idx_tg_exclusive_u(gt + takeTies, lane, sg, scratch);

    device uint* out = sel + t * K;
    uint taken = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint k = QWEN4_IDX_KEY(i);
        bool pick = k > res;
        if (k == res && taken < takeTies) { pick = true; taken += 1u; }
        if (pick) { out[offset] = i; offset += 1u; }
    }
    #undef QWEN4_IDX_KEY
    if (lid == 0u) { selCount[t] = K; }
}

static inline float qwen4_sattn_tg_sum(float value, uint lane, uint sg, uint sgs,
                                       threadgroup float* partial) {
    float s = simd_sum(value);
    if (lane == 0u) { partial[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < sgs ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) { partial[0] = v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

// `attention_prefill_causal_tiled`'s loop over a row's selected keys: the
// selected blocks in ascending order, then the tail. A dense row walks
// 0 ... abs_q as the original does. One threadgroup per (query, q head),
// headDim threads; grid (T, numQHeads).
[[kernel, max_total_threads_per_threadgroup(512)]]
kernel void qwen4_attn_prefill_sparse(
    device const half* Q        [[buffer(0)]],
    device const half* K        [[buffer(1)]],
    device const half* V        [[buffer(2)]],
    device       half* O        [[buffer(3)]],
    constant Qwen4SparseAttnParams& p [[buffer(4)]],
    device const uint* sel      [[buffer(5)]],   // [T, budgetBlocks]
    device const uint* selCount [[buffer(6)]],   // [T]
    uint3 tg   [[threadgroup_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  sgs  [[simdgroups_per_threadgroup]])
{
    const uint t = tg.x;
    const uint qh = tg.y;
    if (t >= p.queryCount || qh >= p.numQHeads) return;

    threadgroup float partial[2u * kQwen4IdxMaxSimdGroups];

    const uint d = tid.x;
    const bool owns = d < p.headDim;
    const uint kvh = qh / (p.numQHeads / p.numKVHeads);
    const uint abs_q = p.startPosition + t;
    const bool dense = selCount[t] == kQwen4IdxDense;
    const uint complete = (abs_q + 1u) / p.blockSize;
    const uint selectedKeys = p.budgetBlocks * p.blockSize;
    const uint total = dense ? abs_q + 1u : selectedKeys + (abs_q + 1u - complete * p.blockSize);
    device const uint* rowSel = sel + t * p.budgetBlocks;

    device const half* q_row = Q + t * p.qTokenStride + qh * p.headDim;
    const float qv = owns ? float(q_row[d]) : 0.0f;
    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float acc = 0.0f;

    for (uint it = 0; it < total; ++it) {
        uint key;
        if (dense) {
            key = it;
        } else if (it < selectedKeys) {
            key = rowSel[it / p.blockSize] * p.blockSize + it % p.blockSize;
        } else {
            key = complete * p.blockSize + (it - selectedKeys);
        }
        device const half* k_row = K + key * p.kvTokenStride + kvh * p.headDim;
        const float kv = owns ? float(k_row[d]) : 0.0f;
        const float score = qwen4_sattn_tg_sum(qv * kv, lane, sg, sgs,
                                               partial + (it & 1u) * kQwen4IdxMaxSimdGroups) * p.scale;

        const float new_max = max(row_max, score);
        const float old_scale = row_sum > 0.0f ? fast::exp(row_max - new_max) : 0.0f;
        const float new_scale = fast::exp(score - new_max);
        if (owns) {
            device const half* v_row = V + key * p.kvTokenStride + kvh * p.headDim;
            acc = fma(new_scale, float(v_row[d]), acc * old_scale);
        }
        row_sum = row_sum * old_scale + new_scale;
        row_max = new_max;
    }

    if (owns) {
        device half* out_row = O + t * p.oTokenStride + qh * p.headDim;
        out_row[d] = row_sum > 0.0f ? half(acc / row_sum) : half(0.0f);
    }
}

// Decode, one query at startPosition with C > budgetBlocks: copies its
// selected K/V rows (blocks ascending, then the tail) to row 0, 1, … of gK and
// gV. Grid: rows * kvTokenStride / 4 threads.
kernel void qwen4_attn_gather_kv(
    device const half4* K   [[buffer(0)]],
    device const half4* V   [[buffer(1)]],
    device       half4* gK  [[buffer(2)]],
    device       half4* gV  [[buffer(3)]],
    device const uint*  sel [[buffer(4)]],   // [budgetBlocks]
    constant Qwen4SparseAttnParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const uint width = p.kvTokenStride / 4u;
    const uint r = gid / width;
    const uint e = gid % width;
    const uint abs_q = p.startPosition;
    const uint complete = (abs_q + 1u) / p.blockSize;
    const uint selectedKeys = p.budgetBlocks * p.blockSize;
    const uint total = selectedKeys + (abs_q + 1u - complete * p.blockSize);
    if (r >= total) return;
    const uint key = r < selectedKeys
        ? sel[r / p.blockSize] * p.blockSize + r % p.blockSize
        : complete * p.blockSize + (r - selectedKeys);
    gK[r * width + e] = K[key * width + e];
    gV[r * width + e] = V[key * width + e];
}
