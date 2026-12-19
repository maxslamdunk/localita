# Results: GGUF resident projections (Phase 4b)

Kernel micro-benchmarks and tests, scored against [`targets.md`](targets.md)
(`92df715`, written before the kernels). These are profiling numbers, not
tok/s. The kernels are not wired into the runner (Phase 5), so there is no
phone A/B. [`api.md`](api.md) documents the encode API for Phase 5.

## Correctness (Mac, M1)

- **CPU reference** (`GGUFResidentReference`): bit-exact against ggml's
  `dequantize_row_*` on 32 seeded golden blocks per type (llama.cpp@e922afc).
  The blocks come from `golden_blocks_resident.py`, `golden_dequant_resident.c`
  and `golden_stubs.c`.
- **GPU block decoders:** bit-exact against the reference, 16 × 1024 per type
  (`qwen4_gguf_dequant_rows_<s>`).
- **GEMV and MPP:** inside `Tolerance.fp16Reduction` against an FP64 product
  of the reference. The tests use odd row and token counts and a weight offset
  of 2 bytes. The worst MPP margin was 4.2×10⁻⁴.
- **Fused row ranges:** split into three parts and encoded into one open
  encoder, at t = 1 and t = 70, with even but unaligned y offsets. Misaligned
  weight and x offsets throw.
- **Pipeline selection:** every resident shape selects
  `qwen4_gguf_gemv(16)_<s>` at t = 1 and `qwen4_gguf_mpp_<s>` at t = 2, 70 and
  1024. A shape outside that (conv1d's 4-wide rows) throws.
- **Full suite:** `Scripts/test.sh` passed with these kernels, 2297 tests in
  324 suites. That run predates `encode(encoder:)` and its test, which were
  run on their own afterwards (`Qwen4GGUFLinearTests`, 7 tests).

## Benchmarks: M1 (`bench-m1.txt`)

The run was `QWEN4_KERNEL_BENCH=1 Scripts/test.sh --filter
Qwen4GGUFLinearBench` at `df2faa7`, with no other GPU work on the Mac and a
2 s pause between shapes.

- **GEMV:** weight GB/s against the floor, `qwen4_int8_gemv_f16` (8.5 bits per
  weight) at the same M × K. Weights rotate over ≥ 64 MiB of copies.
- **MPP:** TFLOP/s at t = 1024 against `qwen4_mpp_int8_affine_f16`.
- `bench-m1-contended-before-dot16.txt` is an earlier run. Another agent's
  tests shared the GPU during it, and it predates `dot16`. It is kept only for
  the record.

| Type | M × K | GEMV ms | GB/s ratio | Time vs floor | MPP ratio |
| --- | --- | --- | --- | --- | --- |
| Q6_K | 248,320 × 2048 (head) | 6.938 | **1.03** | 1.33× faster | — |
| Q6_K | 2048 × 4096 | 0.162 | 0.77 | 1.00× | 1.00 |
| Q5_K | 12,288 × 2048 | 0.341 | **0.90** | 1.38× | 0.98 |
| Q5_K | 8192 × 2048 | 0.226 | **0.88** | 1.35× | 0.98 |
| Q5_K | 2048 × 4096 | 0.156 | 0.67 | 1.04× | 0.99 |
| Q4_K | 12,288 × 2048 | 0.311 | 0.78 | 1.47× | 1.00 |
| Q4_K | 2048 × 4096 | 0.137 | 0.62 | 1.17× | 1.01 |
| IQ4_XS | 12,288 × 2048 | 0.236 | **1.03** | 2.07× | 1.03 |
| IQ4_XS | 8192 × 2048 | 0.162 | **0.94** | 1.88× | 1.03 |
| IQ4_XS | 2048 × 4096 | 0.130 | 0.68 | 1.36× | 1.04 |
| Q8_0 | 512 × 2048 | 0.036 | **1.17** | 1.17× | 1.02 |
| Q8_0 | 2048 × 512 | 0.037 | **1.08** | 1.08× | 1.02 |
| Q8_0 | 8192 × 256 | 0.058 | **1.30** | 1.30× | 1.02 |
| Q8_0 | 260 × 8192 | 0.061 | **0.98** | 0.98× | 1.03 |
| BF16 | 512 × 2048 | 0.046 | **1.37** | 0.73× | 1.03 |
| BF16 | 256 × 2048 | 0.028 | **2.26** | 1.20× | 1.02 |
| BF16 | 8192 × 2048 | 0.604 | **0.96** | 0.51× | 1.04 |
| BF16 | 2048 × 2048 | 0.160 | **1.17** | 0.62× | 1.03 |

**Scoring against the targets:**

- **MPP: met.** Every type is at 0.98–1.04× the floor's TFLOP/s, against the
  target of ≥ 0.8.
- **GEMV: accept met, target missed on 5 of 18 shapes.** Every shape is
  ≥ 0.6×. 13 shapes reach ≥ 0.8×. Five are below 0.8:
  - all four M = 2048, K = 4096 shapes (`attn_output` / `ssm_out`), at
    0.62–0.77;
  - Q4_K 12,288 × 2048, at 0.78.
- **The weak shape is one of the smallest.** At 0.13–0.16 ms per product, a
  fixed cost per dispatch counts for more against half the floor's bytes. Even
  there, every K-quant is as fast as the 8-bit floor or faster in absolute
  time (1.00–1.36×).
- **A probe supports the fixed cost, and shows the small shapes are noisy**
  (`bench-m1-size-probe.txt`, GEMV only, with the bench's shape list
  temporarily replaced). It reran K = 4096 at M = 2048, 4096 and 8192:
  - The ratio rose with M: Q5_K 0.87 / 0.90 / 0.94, Q4_K 0.60 → 0.80 at 8192,
    IQ4_XS 0.82 → 0.98.
  - The same 2048 × 4096 shapes moved by up to 0.2 between the two runs: Q5_K
    0.67 → 0.87, IQ4_XS 0.68 → 0.82.

  So the M1's small-shape ratios are within its noise of the target. Q4_K is
  the consistent laggard at 0.60–0.62. Its decode does the most work per byte
  (6-bit scale/min unpacking per 32 values).
- **BF16** is 16 bits per weight. It is slower than the 8-bit floor in
  absolute time, as its bytes say, while matching its GB/s.

**Decode, all resident GEMVs per token:** 40.8 ms on the M1 against 51.4 ms
for the floor kernel at the same shapes. This sums each tensor's bench time
over layers 0–39 plus the head. It leaves out `ssm_beta_alpha` (64 rows),
`indexer.k_proj` (128 rows) and `output_hc_*`, which have no row of their own
in the bench. It is a sum of isolated kernels, not a forward pass.

## Benchmarks: A19 (pending)

The phone was in use by another session's A/B when this was written. To run
when the phone lock is free, with the test bundle built at `df2faa7` in
`.build/xcdd-test`:

```bash
# device kernel suites (all, includes Qwen4GGUFLinearTests)
xcodebuild test-without-building -project iOS/TurboFieldfareiOS.xcodeproj -scheme TurboFieldfareiOS \
  -destination 'id=<udid>' -derivedDataPath .build/xcdd-test
# the 4b bench alone (one suite at a time: concurrent bench suites contaminate each other)
TEST_RUNNER_QWEN4_KERNEL_BENCH=1 xcodebuild test-without-building -project iOS/TurboFieldfareiOS.xcodeproj \
  -scheme TurboFieldfareiOS -destination 'id=<udid>' -derivedDataPath .build/xcdd-test \
  -only-testing:TurboFieldfareiOSTests/Qwen4GGUFLinearBench
```

The A19's matrix units are real, unlike the M1's emulation, so the MPP ratio
there is the decisive one. If an A19 GEMV falls under 0.6×, `targets.md`
names the next step: wider loads, which need a repack.
