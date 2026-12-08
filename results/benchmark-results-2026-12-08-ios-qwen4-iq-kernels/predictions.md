# Predictions: GGUF codebook expert kernels for Qwen4 decode, iPhone 17

Written 2026-12-08, before any phone run of these kernels. This is step 1 of
the IQ3_XXS expert plan: before the format, the repacker or the runtime is
built, measure whether the GPU decodes ISTA-DASLab's codebook experts
(`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, IQ3_XXS build) fast enough for the
smaller reads to pay.

## The bench

- **Suite:** `Tests/TurboFieldfare/Core/Kernels/MoE/Qwen4IQKernelBench.swift`.
  It holds prototype kernels compiled from source at test time, a CPU dequant
  check (`checkAgainstCPU`), and timings (`routedTimings`). Run it on the
  phone as:
  ```bash
  TEST_RUNNER_QWEN4_KERNEL_BENCH=1 xcodebuild test -project iOS/TurboFieldfareiOS.xcodeproj \
    -scheme TurboFieldfareiOS -destination 'id=<udid>' \
    -only-testing:TurboFieldfareiOSTests/Qwen4IQKernelBench
  ```
- **Build and data:** Debug test bundle, random weights.
- **The work:** one layer's routed experts, 8 experts, at the real shapes:
  - phase 1 is gate and up, 512 × 2048;
  - phase 2 is down, 2048 × 512.
- **The types:**
  - **IQ3_S** is 110 B per 256 values. It is the type of all three
    projections in 20 of the build's 40 layers, the 1,351,680 B ones.
  - **IQ2_XXS** is 66 B per 256 values. It stands for the 2-bit family
    (IQ2_XXS, IQ2_XS, IQ2_S) that fills the smaller layers.
- **Timing:**
  - Each case encodes 80 iterations into one command buffer. The median of
    5 buffers is the result.
  - Weights rotate through 6 sets of 8 experts.
  - Today's 4/4/5-bit affine kernels run first and last in the same process,
    as the baseline and the drift check.
- **Variants:**
  - **Codebook placement:** in `constant` memory, or staged in threadgroup
    memory (`tg`).
  - **Phase 1 mapping:**
    - `p1`: each lane covers 64 inputs held in registers;
    - `v2`: each lane covers one sub-block, with x streamed 32 values at a
      time.
  - **Signs:** a select per value, or `isign`, which negates the packed grid
    bytes as integers, (g ^ 0xFF) + 1 under a byte mask.
  - **`fake`:** arithmetic instead of the lookup. Its values are wrong; it is
    a bound on what the lookups cost.

## What the Mac showed first (prototype probes, M1, not the gate)

Median µs per layer, from `mac-m1-probe.txt`. Affine is the first and last
pass.

| kernel | phase 1 | phase 2 | both | GB/s, both |
| --- | --- | --- | --- | --- |
| affine 4/4/5 (today) | 179 / 170 | 151 / 141 | 326 / 311 | 47 / 49 |
| IQ3_S, first version (`const-p1-r8`) | 335 | 170 | 506 | 21 |
| IQ3_S `v2-tg-isign` | 211 | 149 | 361 | 30 |
| IQ3_S `v2-fake-isign` (no lookup) | 191 | 142 | 334 | — |
| IQ2_XXS `v2-tg-isign` | 198 | 126 | 329 | 20 |

Every real variant matched the CPU dequant on the M1. The worst relative
error was 2e-7 (acts) and 2e-7 (y).

**The reading:**

- On the M1 the codebook kernels are bound by arithmetic and latency, not by
  bytes.
- Integer signs were the largest gain, −31% in IQ3_S phase 1.
- The lookups themselves cost about 30 µs in IQ3_S phase 1, and nothing
  measurable in IQ2_XXS.
- More rows per simdgroup made it much worse (phase 1 at 480–800 µs),
  because the grid fell to 128 threadgroups.

## The gate, restated

The plan's first gate said the codebook kernels must not take more routed
GPU time than today's 243 µs per layer. That bar is stricter than the
arithmetic needs:

- **The savings:** the speed estimate for IQ3_XXS was +35–55% tok/s, from
  fewer `io` bytes. That is 59–80 ms less per token, from 226 ms at the
  keep-alive's short case (`results/benchmark-results-2026-12-06-ios-gpu-idle/`).
- **The cost:** the routed GPU work runs once per layer, 40 layers per token.
  Each extra 100 µs per layer is 4 ms per token, even if all of it lands on
  the critical path.
- **The new bar:** step 2 goes ahead if IQ3_S `both` is at most **2× the
  affine `both`** measured in the same run, about 490 µs. That costs at most
  ~10 ms per token, 12–16% of the estimated saving.

## Predictions (iPhone 17, median µs per layer, 8 experts)

1. **Affine baseline:** `both` is 230–260 µs, against the 243 µs measured on
   2026-12-06. First and last pass agree within 10%.
2. **IQ3_S, best variant (`v2-tg-isign` expected):** `both` is
   **200–330 µs**, 0.8–1.35× affine. Its GB/s stays **under 50**: it does not
   reach the 62.5 GB/s roofline the affine kernels hit. So the phone is bound
   by arithmetic too, though less tightly than the M1. The phone runs the
   memory-bound affine kernel 1.3× faster than the M1 (243 against 311–326 µs),
   and its share of arithmetic per byte is not larger.
3. **IQ2_XXS, best variant:** `both` is **170–280 µs**. It is no faster than
   IQ3_S in proportion to its bytes, which are 60% of IQ3_S's.
4. **Ordering, IQ3_S phase 1:** `v2-tg-isign` ≤ `tg-p1-r8-isign` <
   `const-p1-r8`, as on the M1.
5. **Controls:**
   - `checkAgainstCPU` passes on the phone for every real variant, with a
     relative error of 1e-4 or better against the CPU dequant.
   - The affine drift is within 10% between the first and last pass.

**The mechanism:**

- Codebook decode costs ~6 integer and float ops per value; affine INT4
  costs ~3.
- At under 2 bytes per 4 values, the GPU's arithmetic, not memory, sets the
  pace.

**What would falsify it:**

- **IQ3_S `both` above 490 µs** fails the gate. The plan then stops at
  step 1, or needs a different kernel design before step 2.
- **IQ3_S under 180 µs, or above 55 GB/s,** would mean the phone is
  bandwidth-bound where the M1 is not. That falsifies prediction 2's
  mechanism, and it would make the speed estimate's GPU term optimistic in
  the other direction.
- **Any variant failing `checkAgainstCPU`** on the phone. Apple10 is not
  Apple7.
