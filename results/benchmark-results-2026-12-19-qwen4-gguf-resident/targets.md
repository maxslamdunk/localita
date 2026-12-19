# Targets: GGUF resident projections (Phase 4b)

Written 2026-12-19, before the kernels.

## Scope

Decode GEMV and matrix-unit prefill matmul kernels for the resident
(non-expert) tensor types of ISTA's Qwen4 build: Q4_K, Q5_K, Q6_K, IQ4_XS, GGUF
Q8_0 and BF16. The router, the shared-expert gate and conv1d are stored F32 in
the GGUF and BF16 here. The shapes are from
[`gguf_tensors.json`](../research-results-2026-12-18-qwen4-inherited-assumptions/gguf_tensors.json),
layers 0–39.

The kernels reuse the routed-prefill loader: one `decode16` struct per type in
`qwen4_gguf_loader.metal`. They are not wired into `Qwen4ForwardRunner`; that
is Phase 5. Kernel micro-benchmarks only. All numbers below are profiling.

## Shapes and bytes

M is output rows, K is input columns (GGUF `ne1`, `ne0`).

| Type | Tensors (count) | M × K | MiB each | MiB per decode token |
| --- | --- | --- | --- | --- |
| Q6_K | `output` (1) | 248,320 × 2048 | 397.9 | 397.9 |
| Q6_K | `attn_output`, `ssm_out` (9) | 2048 × 4096 | 6.56 | 59.1 |
| Q5_K | `attn_qkv_gate` (14), `attn_q` (3) | 12,288 / 8192 × 2048 | 16.5 / 11.0 | 264.0 |
| Q5_K | `attn_output`, `ssm_out` (20) | 2048 × 4096 | 5.5 | 110.0 |
| Q4_K | `attn_qkv_gate` (6), `attn_q` (1), `attn_output` + `ssm_out` (7) | as above | 13.5 / 9.0 / 4.5 | 121.5 |
| IQ4_XS | `attn_qkv_gate` (10), `attn_q` (6), `ssm_out` (4) | as above | 12.75 / 8.5 / 4.25 | 195.5 |
| Q8_0 | shared expert gate / up (80), down (40) | 512 × 2048, 2048 × 512 | 1.06 | 127.5 |
| Q8_0 | `hc_*_up` (80) | 8192 × 256 | 2.12 | 170.0 |
| Q8_0 | `hc_*_down_inject` (80) | 260 × 8192 | 2.16 | 172.7 |
| BF16 | `attn_k`/`v`, indexer, router, `ssm_beta_alpha`, PLE, `output_hc_*` | 64–8192 × 256–8192 | 0.25–32 | ~160 |

Decode reads about 1.78 GiB of resident weights per token: 2.75 GiB, less the
BF16 embedding table, which is a row gather, not a GEMV. That is ~25 ms at
70 GB/s. The Q6_K head is 22% of it.

## The bound

**Decode GEMV (one token) is bound by bandwidth.** It runs 2 FLOP per weight
against 4.25–6.56 bits per weight. The target is a fraction of what the
existing 8-bit GEMV reaches at the same shape. The floor is
`qwen4_int8_gemv_f16`: MLX 8-bit affine, 8.5 bits per weight, 16-byte loads,
measured in the same benchmark. The GGUF blocks are only 2-byte aligned, so
the new kernels use `ushort` loads (`Metal/AGENTS.md`). The ALU cost of the
decode is a few integer ops per weight.

- **Target:** effective GB/s (weight bytes / time) ≥ 0.8× the floor's at the
  same M × K. Then each type is faster than the 8-bit GEMV in absolute time,
  by its bits-per-weight ratio × 0.8.
- **Accept:** ≥ 0.6×.
- **Shapes whose K / 16 is below 32** (K = 256: `hc_*_up`, `output_hc_up`)
  leave half a simdgroup idle in a one-row-per-simdgroup layout. The kernel
  takes 16 lanes per row there.

**Prefill matmul (t = 1024) is bound by compute.** It runs 2 × 1024 FLOP per
weight byte decoded once per 64-token tile, 16 decodes per weight per chunk.
The floor is `qwen4_mpp_int8_affine_f16` on the same tile shape: 1.11 TFLOP/s
on the M1 (emulated matrix units, `bench-m1-simple.txt` of 4a) and 2.78 on the
A19 (4a phone bench, 2048 × 2048 × 1024).

- **Target:** ≥ 0.8× the floor's TFLOP/s at the same shape.
- **Accept:** ≥ 0.6×.

The i-quant routed kernels of 4a reach 0.6 on the M1 and 1.15–1.64 on the A19
with a heavier decode, so the K-quants' lighter decode should land near the
floor.

## Interface

- `qwen4_gguf_gemv_<s>` takes `W` (rows of `row_bytes`), `x` FP16 and `y`
  FP16.
- `qwen4_gguf_mpp_<s>` takes `x` FP16 `[t, xStride]` and `y` FP16
  `[t, yStride]`, both mirroring `Qwen4Linear`.
- `<s>` is one of `q4k`, `q5k`, `q6k`, `iq4xs`, `q8_0`, `bf16`.
- The Swift wrapper, `Qwen4GGUFLinear`, selects the GEMV for t = 1 and the
  matrix units for t > 1. It throws if the type has no pipeline, if K is not a
  multiple of the tile's K (64), or if the device has no tensor ops for t > 1.
  There is no simple fallback.

## What would mean the plan is wrong

- A GEMV under 0.6× of the floor's GB/s would mean the 2-byte loads or the
  decode bound it. The next step is then wider loads where the block size
  allows (Q8_0 34 B and Q6_K 210 B do not; Q4_K 144 B, Q5_K 176 B and IQ4_XS
  136 B are 8-byte multiples). It would need a repack, which is a format
  change.
- A prefill matmul under 0.6× would mean the decode, not the matrix units,
  bounds it at 16 decodes per weight. The fix is 128-token tiles.
