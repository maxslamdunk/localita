# Targets: Qwen4's i-quant routed prefill on the matrix units

Written 2026-12-18, before the kernel exists. This is the audit's item 1
([`results.md`](../research-results-2026-12-18-qwen4-inherited-assumptions/results.md))
and Phase 4a of [the ISTA migration](../../docs/QWEN4_ISTA_MIGRATION.md). The
phone A/B gets its own `predictions.md` before it runs.

## What is being replaced

`qwen4_moe_iq_prefill_phase1_*` / `_phase2_*` in
`Sources/TurboFieldfare/Metal/MoE/qwen4_moe_iq.metal`. They decode every
weight row once per token, in FP32 on the shader cores, with no matrix units.

- **Phone, measured.** The long prompt is 2,951 tokens in chunks of 1024,
  1024 and 903. Routed GPU time is **34.54 of 56.42 GPU-s**
  (profiling run,
  [`prof-long-B.log`](../benchmark-results-2026-12-17-ios-qwen4-grouped-attention/logs/prof-long-B.log)).
  That is 944,320 expert-token pairs × 6.29 MFLOP = 5.94 TFLOP, at
  **172 GFLOP/s**. Per 8,192-pair chunk-layer, that is ~300 ms.
- **M1, measured here** with the micro-benchmark below:
  **543 ms per chunk-layer, 0.095 TFLOP/s**, layer-weighted over ISTA's 13
  type pairs ([`bench-m1-simple.txt`](bench-m1-simple.txt)).

## Shapes and token counts

- **Expert:** D = 2048, F = 512. Gate and up are [F, D] and down is [D, F],
  as GGUF i-quant blocks of 256 values. Blocks are 56–110 B and only 2-byte
  aligned.
- **Routing:** 40 layers, 256 experts, top-8. The runner groups a chunk's
  pairs by expert, sorts the experts by id and cuts them into tiles of 8, one
  command buffer per tile.
- **The real count distribution.** Measured on the phone, long prompt: 25,857
  experts were requested over 120 chunk-layers, so **215.5 experts are active
  per ~1000-token chunk**. That means 36.5 pairs per active expert on average.
  Uniform routing would leave none of the 256 idle; the real routing leaves
  ~40 idle, so the counts are skewed.
- **The synthetic distribution for the micro-benchmark.** Each expert gets a
  log-normal popularity with σ = 2, and each token draws its top-8 without
  replacement. At T = 1024 this gives 217 active experts, which matches the
  phone. In that model the per-expert counts are: median 9, 90th percentile
  92, maximum ~740.

| Unit | Pairs | Useful FLOP | Weight bytes (avg stride 1.19 MB) |
| --- | --- | --- | --- |
| Pair | 1 | 6.29 M (gate+up 4.19 M, down 2.10 M) | |
| Tile (8 experts, avg) | 293 | 1.84 G | 9.5 MB |
| Chunk-layer (T = 1024) | 8,192 | 51.5 G | 258 MB (217 experts) |
| Long prompt (120 chunk-layers) | 944,320 | 5.94 T | 30.7 GB |

The counts are padded to whole tiles of P pairs. At P = 32 a chunk-layer has
411 pair-tiles: 13,152 rows run on the matrix units against 8,192 useful,
**62% efficiency**. The alternatives are P = 16 (650 pair-tiles, 79%) and
P = 64 (296 pair-tiles, 43%). Each pair-tile decodes its expert's weights
once: 3.15 M values, so **1.29 G decoded values per chunk-layer at P = 32**.

## The bound, and the targets

The per-chunk-layer budget on each resource, against a target of ~34 ms:

- **Weight bytes.** Each pair-tile reads its expert, so ~490 MB per
  chunk-layer. At ~60 GB/s on either chip that is **~8 ms**, so this is not
  the bound.
- **Decode ALU.** About 3 instructions per value, so ~3.9 G lane-instructions.
  The A19's 5 GPU cores at ~1 T lane-instr/s give **~4 ms**. This is not the
  bound on the A19 if it overlaps the matrix work. On the M1 the "matrix
  units" are the same shader ALUs (`matmul2d` lowers to simdgroup matrices on
  Apple7), so decode and matrix work add.
- **Matrix work.** 82.7 GFLOP executed per chunk-layer at P = 32.
  - **A19:** this is the bound. Gemma's routed prefill reached
    **2.0 TFLOP/s useful** (PF-19: 8.6 TFLOP in 4.3 s, ~64 pairs per expert,
    32-pair tiles), so it executes at least ~2.5 TFLOP/s. At that rate,
    82.7 GFLOP takes 33 ms.
  - **M1:** the measured floor for a matrix-unit dequant kernel is
    Qwen4's own 8-bit projection, `qwen4_mpp_int8_affine_f16`, at
    **1.11 TFLOP/s** dense (m = n = 2048, t = 1024, this bench). At 62%
    padding efficiency, with IQ decode on the same ALUs, expect about half of
    that.

| | Today | **Target** | Accept (within 1.5×) | Floor (best existing kernel of the kind) |
| --- | --- | --- | --- | --- |
| A19, useful TFLOP/s | 0.172 | **≥ 1.5** | ≥ 1.0 | 2.0 (Gemma routed MPP, PF-19) |
| A19, ms per chunk-layer | ~300 | **≤ 34** | ≤ 52 | |
| A19, long-prompt routed GPU-s | 34.5 | **≤ 4.0** | ≤ 6 | |
| M1, useful TFLOP/s | 0.095 | **≥ 0.5** | ≥ 0.33 | 1.11 dense (`qwen4_mpp_int8_affine_f16`) |
| M1, ms per chunk-layer | 543 | **≤ 103** | ≤ 156 | |

If the A19 bench misses "accept", the next levers are:

1. P = 16 tiles for small experts (less padding);
2. decoding into threadgroup memory once per expert and reusing it across
   pair-tiles (less decode);
3. wider K steps (fewer barriers).

## Design

### The loader (shared with Phase 4b)

`Sources/TurboFieldfare/Metal/Quant/qwen4_gguf_loader.metal`. It has no
kernels, only block decoders and a tile loader. It is compiled after
`qwen4_moe_iq.metal`, whose codebooks it reads; `MetalContext.shaderModules`
sets that order. The contract for a block type `B`:

```metal
struct B {
    static constant constexpr uint kValues;   // values per block: 256, or 32 (GGUF Q8_0)
    static constant constexpr uint kBytes;    // bytes per block
    // Values [16c, 16c + 16) of the block at `blk`, as float, in out[0..3].
    // c < kValues / 16. Loads no wider than ushort: GGUF blocks are only
    // 2-byte aligned (Metal/AGENTS.md).
    static void decode16(device const uint8_t* blk, uint c, thread float4 (&out)[4]);
};

// Rows [row0, row0 + ROWS) of a row-major matrix of B blocks (`row_bytes` per
// row), columns [k0, k0 + KS), into dst[ROWS][KS] as half. Rows at or past
// `row_end` are written as zeros. All threads of the threadgroup call it;
// thread `tid` of `nthreads` takes chunks tid, tid + nthreads, ... Adjacent
// threads take adjacent 16-value chunks of one row.
template <typename B, uint ROWS, uint KS>
void qwen4_gguf_load_tile(device const uint8_t* m, uint row_bytes, uint row0, uint row_end,
                          uint k0, threadgroup half* dst, uint tid, uint nthreads);
```

How 4b extends it, with no change to the matmul kernels:

- **Per new type** (Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, BF16): one `struct` with
  `decode16`, plus a CPU reference decoder matched bit for bit against
  ggml golden blocks. Every type fits the 16-value chunk:
  - K-quant sub-blocks are 16 (Q6_K) or 32 (Q4_K, Q5_K) values;
  - IQ4_XS sub-blocks are 32;
  - a Q8_0 block is 32, so `kValues = 32` and two chunks;
  - BF16 is a pseudo-block of `kValues = 16`, `kBytes = 32`.
- **A decode GEMV** can call `decode16` into registers and dot it with x.
  `decode16` returns float, so nothing is lost before the dot.
- **A resident prefill matmul** instantiates the same tile loader in a dense
  `matmul2d` kernel, A = x rows from device memory.
- **Range caveat for BF16:** half's range is 6e-8 to 65504. BF16 weights
  outside it would flush or overflow in the tile. Check the tensors'
  extremes before relying on it.

### The routed prefill kernels

`Sources/TurboFieldfare/Metal/MoE/qwen4_moe_iq_mpp.metal`, one instance per
type:

- **`qwen4_moe_iq_mpp_gate_up_<type>`.** The grid is (F / 64 row blocks,
  pair-tiles). A threadgroup is 4 simdgroups for one (expert slot, ≤ 32
  pairs, 64 rows of F). For each K step it:
  1. gathers the pairs' FP16 input rows (`h16`, the same FP16 values that
     `h32` widens, so this is exact);
  2. decodes 64 gate and 64 up rows into threadgroup memory as half;
  3. runs two `matmul2d` (32 × 64 × KS) with FP32 accumulation.

  Activations `silu(g) · u` go out as FP16 with a power-of-two scale per pair
  and 64-row block, as in Gemma's PF-19 kernel, so large values keep FP16's
  relative precision.
- **`qwen4_moe_iq_mpp_down_<type>`.** The grid is D / 64 row blocks. Each
  threadgroup owns 64 output rows and walks the tile's 8 slots in order, ≤ 32
  pairs at a time, and adds `w · (down · act)` into `y32`. One threadgroup
  owns each output element, so the adds need no atomics. They happen in slot
  order, the same order as the old kernel, so the result is deterministic.

The pairs, tokens and weights per tile are as before (slot-major lists). A
pair-tile list (slot, first pair, count) is new and drives the gate/up grid.

### No silent fallback

- The wrapper builds both kernels for all six types at init and throws if
  any is missing. A device or toolchain without tensor ops therefore fails at
  model load, loudly.
- `encodePrefill` throws on any shape it does not support.
- The simple kernels are deleted, so there is nothing to fall back to. A
  test asserts that no `qwen4_moe_iq_prefill_*` function is left in the
  library, and that each of the 40 layers' type pairs selects the
  `qwen4_moe_iq_mpp_*` pipelines.
