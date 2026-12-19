# Results: Qwen4 runtime on format 2.0 (ISTA Phase 5), kernels

Scored against `targets.md`, which was committed before the kernels. M1
MacBook Air (Apple7), macOS 26.6.1, `QWEN4_KERNEL_BENCH=1 Scripts/test.sh
--filter Qwen4FormatV2KernelBench`
(`Tests/TurboFieldfare/Core/Kernels/Quant/Qwen4FormatV2KernelBench.swift`).
Median GPU time per dispatch (or per pair of dispatches) over 9 command
buffers. Raw lines: `bench-m1.txt`. A micro-bench, not a phone figure.

## Speed

| Kernel (1.x → 2.0) | T | 1.x µs | 2.0 µs | 2.0 / 1.x | Target | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| embed into 4 streams (int8 → BF16 rows) | 1 | 6.35 | 6.31 | 0.99 | ≤ 20 µs | met |
| | 1024 | 519.8 | 606.3 | 1.17 | ≤ 1.2× | met; reads 2× the row bytes (4 MiB against 2 MiB plus scales) |
| PLE n-gram rows (4-bit → Q8_0) | 1 | 5.64 | 5.46 | 0.97 | ≤ 1.2× | met |
| | 1024 | 327.3 | 51.3 | 0.16 | ≤ 1.2× | met; 51 µs is about 2× the 0.10 ms floor's rate. The 1.x kernel's 327 µs was not looked into: it is 1.x's, unchanged, and it runs once per prefill chunk |
| `hc_norm` + `hc_mix` (BF16 → F32 vector) | 1 | 24.9 | 14.7 | 0.59 | within 5% | met; the 1.x arm ran first and likely paid the pipelines' warm-up, so read this as "no slower" |
| | 1024 | 1796.8 | 1818.8 | 1.01 | within 5% | met |
| `attn_qk_prep` (BF16 → F32) | 1 | 14.3 | 13.5 | 0.94 | within 5% | met |
| | 1024 | 1533.5 | 1531.8 | 1.00 | within 5% | met |
| `ple_gate` + `ple_conv_add` (BF16 → F32) | 1 | 14.9 | 14.3 | 0.96 | within 5% | met |
| | 1024 | 3402.7 | 3395.8 | 1.00 | within 5% | met |
| DeltaNet (conv, `recurrent` → `recurrent_v2`, `gated_norm` → `_v2`) | 1 | 38.8 | 39.8 | 1.03 | ≤ +3% | met (at the edge; 1 µs) |
| | 1024 | 8665.7 | 8647.2 | 1.00 | ≤ +3% | met |

`qwen4_idx_prep` and `qwen4_idx_blocks` were not benched: the indexer runs
only past position 2,051, and their F32 change is the same one-load
difference as the others.

## Correctness

All met; the tests are in `Tests/TurboFieldfare/Core/Kernels/**` (device
bundle):

- `qwen4_embed_bf16_streams`: bit-exact (`Qwen4LinearTests`).
- `qwen4_ple_dequant_rows_q8_0`: bit-exact against `GGUFResidentReference`'s
  Q8_0 decode rounded once to FP16 (`Qwen4PLETests`).
- F32 variants: BF16-representable F32 vectors give the BF16 instantiation's
  output bit for bit; random F32 vectors stay in the existing tolerances
  (`Qwen4HyperConnectionTests`, `Qwen4FullAttentionTests`,
  `Qwen4IndexerTests`, `Qwen4PLETests`).
- `qwen4_deltanet_recurrent_v2` and `qwen4_deltanet_gated_norm_v2`: the same
  layer in grouped (1.x, BF16 `A_log`) and tiled (2.0, F32 `ssm_a`, `dt_bias`
  and norm) layout gives the same output after un-permuting, inside the
  tolerance (`Qwen4DeltaNetTiledTests`). No bitwise test here: `-exp` in F32
  on the GPU against the CPU's makes the two arms differ by rounding.

## The runner on a synthetic 2.0 folder (Mac)

`Tests/TurboFieldfare/Core/Runtime/Qwen4FormatV2RunnerTests.swift`, on a
4-layer folder built from random GGUF blocks with the real shapes and a mix
of the real types. A 5-token prefill (matrix units) and 2 decode steps
(GEMVs), each block compared from the GPU's own input against an FP32 CPU
forward. Worst relative L2 error per block, bound 5e-3:

| ple_out | attn_mix | mixer_out | mlp_mix | mlp_out | layer_out | final_hidden | logits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2.7e-4 | 2.1e-4 | 9.0e-4 | 2.1e-4 | 5.8e-4 | 3.7e-5 | 2.1e-4 | 2.2e-4 |

Router top-8 sets match where the logits separate (≥ 1e-3), weights within
2e-3. Reading DeltaNet in 1.x's grouped order instead gives an error above
0.2, so the test sees the head order.

## Device kernel suites (iPhone 17, Apple10)

`xcodebuild test-without-building` (Debug, built at `2e5d68f`'s code), 2026-12-19,
plugged in: **284 tests in 76 suites passed**, 444 s. They include Phase 4b's
`Qwen4GGUFLinearTests` and `GGUFIQReferenceTests`, and this phase's changed or
new suites: `Qwen4DeltaNetTiledTests`, `Qwen4PLETests`,
`Qwen4HyperConnectionTests`, `Qwen4FullAttentionTests`, `Qwen4IndexerTests`,
`Qwen4LinearTests`. The benches skip without `QWEN4_KERNEL_BENCH`. Summary:
`logs/device-kernel-suites.log`.
